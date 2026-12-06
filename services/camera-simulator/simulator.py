"""Simulates a network of retinal cameras.

Each event: upload a fundus image to object storage, then publish its metadata to Kafka.
"""
import json
import logging
import os
import random
import re
import signal
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.client import Config
from botocore.exceptions import BotoCoreError, ClientError
from confluent_kafka import KafkaException, Producer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("camera-simulator")

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
TOPIC = os.getenv("KAFKA_TOPIC_IMAGES", "retina-images")
S3_ENDPOINT = os.getenv("MINIO_ENDPOINT", "minio:9000")
S3_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
S3_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin123")
BUCKET = os.getenv("MINIO_BUCKET", "retina-images")
SAMPLE_DIR = Path(os.getenv("SAMPLE_DIR", "/data/sample"))
RATE = float(os.getenv("RATE", "1"))              # average images per second
MAX_EVENTS = int(os.getenv("MAX_EVENTS", "0"))    # 0 = run forever

IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}

CENTERS = [
    {"center_id": "PHARMA-PARIS-01", "city": "Paris", "cameras": 3},
    {"center_id": "PHARMA-LYON-01", "city": "Lyon", "cameras": 2},
    {"center_id": "GP-MARSEILLE-01", "city": "Marseille", "cameras": 2},
    {"center_id": "OPTIC-LILLE-01", "city": "Lille", "cameras": 1},
    {"center_id": "PHARMA-BORDEAUX-01", "city": "Bordeaux", "cameras": 1},
    {"center_id": "GP-TOULOUSE-01", "city": "Toulouse", "cameras": 1},
]

running = True


def stop(signum, _frame) -> None:
    global running
    log.info("Signal %s received, stopping", signum)
    running = False


def retry(action, what: str, attempts: int = 30, delay: float = 2.0):
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except (BotoCoreError, ClientError, KafkaException) as exc:
            log.warning("%s not ready (%d/%d): %s", what, attempt, attempts, exc)
            time.sleep(delay)
    log.error("%s unreachable, giving up", what)
    sys.exit(1)


def load_images() -> list[Path]:
    images = sorted(p for p in SAMPLE_DIR.glob("*") if p.suffix.lower() in IMAGE_TYPES)
    if not images:
        log.error("No images found in %s", SAMPLE_DIR)
        sys.exit(1)
    log.info("Loaded %d sample images from %s", len(images), SAMPLE_DIR)
    return images


def true_grade(image: Path) -> int | None:
    # Ground truth from file name (e.g. grade3_severe_1.jpg), simulation only
    match = re.match(r"grade(\d)", image.name)
    return int(match.group(1)) if match else None


def make_s3():
    return boto3.client(
        "s3",
        endpoint_url=f"http://{S3_ENDPOINT}",
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
        config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 3}),
        region_name="us-east-1",
    )


def ensure_bucket(s3) -> None:
    try:
        s3.head_bucket(Bucket=BUCKET)
    except ClientError as exc:
        if exc.response["Error"]["Code"] not in ("404", "NoSuchBucket"):
            raise
        s3.create_bucket(Bucket=BUCKET)
        log.info("Bucket %s created", BUCKET)


def make_producer() -> Producer:
    return Producer({
        "bootstrap.servers": KAFKA_BOOTSTRAP,
        "client.id": "camera-simulator",
        "acks": "all",
        "linger.ms": 20,
    })


def check_topic(producer: Producer) -> None:
    metadata = producer.list_topics(timeout=5)
    if TOPIC not in metadata.topics:
        raise KafkaException(f"topic {TOPIC} does not exist yet")


def on_delivery(err, msg) -> None:
    if err is not None:
        log.error("Delivery failed for key %s: %s", msg.key(), err)


def send_one(s3, producer: Producer, image: Path) -> None:
    center = random.choice(CENTERS)
    captured_at = datetime.now(timezone.utc)
    image_id = str(uuid.uuid4())
    suffix = image.suffix.lower()
    object_key = f"raw/{captured_at:%Y-%m-%d}/{center['center_id']}/{image_id}{suffix}"

    s3.upload_file(str(image), BUCKET, object_key, ExtraArgs={"ContentType": IMAGE_TYPES[suffix]})

    event = {
        "image_id": image_id,
        "patient_id": f"P-{random.randint(1, 50000):05d}",
        "center_id": center["center_id"],
        "center_city": center["city"],
        "camera_id": f"{center['center_id']}-CAM{random.randint(1, center['cameras'])}",
        "bucket": BUCKET,
        "object_key": object_key,
        "content_type": IMAGE_TYPES[suffix],
        "captured_at": captured_at.isoformat(),
        "true_grade": true_grade(image),
    }
    # Key by center: events from one center stay ordered in one partition
    producer.produce(TOPIC, key=center["center_id"], value=json.dumps(event), on_delivery=on_delivery)
    producer.poll(0)
    log.info("Sent %s from %s (true grade: %s)", image_id[:8], center["city"], event["true_grade"])


def main() -> None:
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    images = load_images()
    s3 = make_s3()
    retry(lambda: ensure_bucket(s3), "Object storage")
    producer = make_producer()
    retry(lambda: check_topic(producer), "Kafka")

    log.info("Streaming to topic %s at ~%.2f images/s", TOPIC, RATE)
    sent = 0
    while running and (MAX_EVENTS == 0 or sent < MAX_EVENTS):
        try:
            send_one(s3, producer, random.choice(images))
            sent += 1
        except (BotoCoreError, ClientError, KafkaException, BufferError) as exc:
            log.error("Send failed, retrying next cycle: %s", exc)
        # Poisson arrivals: random gaps, like real patients
        time.sleep(random.expovariate(RATE))

    producer.flush(10)
    log.info("Stopped after %d events", sent)


if __name__ == "__main__":
    main()
