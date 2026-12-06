"""Speed layer worker.

Kafka event -> fetch image from object storage -> grade via inference API
-> store result in Postgres -> publish alert if urgent.
"""
import json
import logging
import os
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import PurePosixPath

import boto3
import httpx
import psycopg
from botocore.client import Config
from botocore.exceptions import BotoCoreError, ClientError
from confluent_kafka import Consumer, KafkaError, KafkaException, Producer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("stream-processor")
logging.getLogger("httpx").setLevel(logging.WARNING)

KAFKA_BOOTSTRAP = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
TOPIC_IMAGES = os.getenv("KAFKA_TOPIC_IMAGES", "retina-images")
TOPIC_ALERTS = os.getenv("KAFKA_TOPIC_ALERTS", "screening-alerts")
GROUP_ID = os.getenv("KAFKA_GROUP_ID", "stream-processor")
S3_ENDPOINT = os.getenv("MINIO_ENDPOINT", "minio:9000")
S3_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
S3_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin123")
API_URL = os.getenv("INFERENCE_API_URL", "http://inference-api:8000")
PG_DSN = (
    f"host={os.getenv('POSTGRES_HOST', 'postgres')} "
    f"port={os.getenv('POSTGRES_PORT', '5432')} "
    f"dbname={os.getenv('POSTGRES_DB', 'screening')} "
    f"user={os.getenv('POSTGRES_USER', 'screening')} "
    f"password={os.getenv('POSTGRES_PASSWORD', 'screening')}"
)

REQUIRED_FIELDS = ("image_id", "patient_id", "center_id", "bucket", "object_key", "captured_at")

INSERT_SQL = """
INSERT INTO screenings (
    image_id, patient_id, center_id, center_city, camera_id, captured_at, processed_at,
    grade, label, confidence, is_urgent, inference_ms, latency_ms, true_grade
) VALUES (
    %(image_id)s, %(patient_id)s, %(center_id)s, %(center_city)s, %(camera_id)s,
    %(captured_at)s, %(processed_at)s, %(grade)s, %(label)s, %(confidence)s,
    %(is_urgent)s, %(inference_ms)s, %(latency_ms)s, %(true_grade)s
)
ON CONFLICT (image_id) DO NOTHING
"""

running = True


class TransientError(Exception):
    """Temporary failure: retry the same message."""


class InvalidMessage(Exception):
    """Unprocessable message: log and skip."""


def stop(signum, _frame) -> None:
    global running
    log.info("Signal %s received, stopping", signum)
    running = False


def wait_for(check, what: str, attempts: int = 60, delay: float = 2.0) -> None:
    for attempt in range(1, attempts + 1):
        try:
            check()
            log.info("%s is ready", what)
            return
        except Exception as exc:  # any failure means "not ready yet"
            log.warning("%s not ready (%d/%d): %s", what, attempt, attempts, exc)
            time.sleep(delay)
    log.error("%s unreachable, giving up", what)
    sys.exit(1)


class Processor:
    def __init__(self) -> None:
        self.s3 = boto3.client(
            "s3",
            endpoint_url=f"http://{S3_ENDPOINT}",
            aws_access_key_id=S3_ACCESS_KEY,
            aws_secret_access_key=S3_SECRET_KEY,
            config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 3}),
            region_name="us-east-1",
        )
        self.http = httpx.Client(base_url=API_URL, timeout=15.0)
        self.db: psycopg.Connection | None = None
        self.consumer = Consumer({
            "bootstrap.servers": KAFKA_BOOTSTRAP,
            "group.id": GROUP_ID,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,  # commit only after the result is stored
        })
        self.alerts = Producer({"bootstrap.servers": KAFKA_BOOTSTRAP, "client.id": "stream-processor"})

    # --- Startup checks ---

    def check_db(self) -> None:
        self.connect_db()

    def check_api(self) -> None:
        self.http.get("/health").raise_for_status()

    def check_kafka(self) -> None:
        topics = self.consumer.list_topics(timeout=5).topics
        missing = {TOPIC_IMAGES, TOPIC_ALERTS} - set(topics)
        if missing:
            raise KafkaException(f"missing topics: {missing}")

    def connect_db(self) -> None:
        self.db = psycopg.connect(PG_DSN, autocommit=True, connect_timeout=5)

    # --- Pipeline steps ---

    def parse(self, raw: bytes) -> dict:
        try:
            event = json.loads(raw)
            missing = [f for f in REQUIRED_FIELDS if not event.get(f)]
            if missing:
                raise InvalidMessage(f"missing fields: {missing}")
            event["captured_at"] = datetime.fromisoformat(event["captured_at"])
            return event
        except (ValueError, TypeError) as exc:
            raise InvalidMessage(f"bad payload: {exc}") from exc

    def fetch_image(self, event: dict) -> bytes:
        try:
            obj = self.s3.get_object(Bucket=event["bucket"], Key=event["object_key"])
            return obj["Body"].read()
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("NoSuchKey", "404"):
                raise InvalidMessage(f"image not found: {event['object_key']}") from exc
            raise TransientError(f"object storage: {exc}") from exc
        except BotoCoreError as exc:
            raise TransientError(f"object storage: {exc}") from exc

    def predict(self, image: bytes, event: dict) -> dict:
        filename = PurePosixPath(event["object_key"]).name
        content_type = event.get("content_type", "image/jpeg")
        try:
            response = self.http.post("/predict", files={"file": (filename, image, content_type)})
        except httpx.TransportError as exc:
            raise TransientError(f"inference API: {exc}") from exc
        if response.status_code >= 500:
            raise TransientError(f"inference API returned {response.status_code}")
        if response.status_code >= 400:
            raise InvalidMessage(f"inference API rejected image: {response.status_code} {response.text}")
        return response.json()

    def save(self, row: dict) -> bool:
        """Return False if the image was already stored (duplicate delivery)."""
        try:
            if self.db is None or self.db.closed:
                self.connect_db()
            return self.db.execute(INSERT_SQL, row).rowcount == 1
        except psycopg.OperationalError as exc:
            self.db = None
            raise TransientError(f"database: {exc}") from exc

    def publish_alert(self, row: dict) -> None:
        alert = {
            "image_id": row["image_id"],
            "patient_id": row["patient_id"],
            "center_id": row["center_id"],
            "center_city": row["center_city"],
            "grade": row["grade"],
            "label": row["label"],
            "confidence": row["confidence"],
            "processed_at": row["processed_at"].isoformat(),
        }
        self.alerts.produce(TOPIC_ALERTS, key=row["center_id"], value=json.dumps(alert))
        self.alerts.poll(0)

    def handle(self, raw: bytes) -> None:
        event = self.parse(raw)
        image = self.fetch_image(event)
        result = self.predict(image, event)
        processed_at = datetime.now(timezone.utc)

        row = {
            "image_id": event["image_id"],
            "patient_id": event["patient_id"],
            "center_id": event["center_id"],
            "center_city": event.get("center_city"),
            "camera_id": event.get("camera_id"),
            "captured_at": event["captured_at"],
            "processed_at": processed_at,
            "grade": result["grade"],
            "label": result["label"],
            "confidence": result["confidence"],
            "is_urgent": result["is_urgent"],
            "inference_ms": result["inference_ms"],
            "latency_ms": round((processed_at - event["captured_at"]).total_seconds() * 1000, 1),
            "true_grade": event.get("true_grade"),
        }
        if not self.save(row):
            log.info("Duplicate %s ignored", row["image_id"][:8])
            return
        if row["is_urgent"]:
            self.publish_alert(row)

        log.info(
            "Graded %s from %s: %s (%.2f)%s, latency %.0f ms",
            row["image_id"][:8], row["center_city"], row["label"], row["confidence"],
            " URGENT" if row["is_urgent"] else "", row["latency_ms"],
        )

    # --- Main loop ---

    def process(self, msg) -> None:
        delay = 1.0
        while running:
            try:
                self.handle(msg.value())
                break
            except InvalidMessage as exc:
                log.warning("Skipping message at offset %s: %s", msg.offset(), exc)
                break
            except TransientError as exc:
                log.warning("Retrying in %.0fs: %s", delay, exc)
                time.sleep(delay)
                delay = min(delay * 2, 30)
        else:
            return  # stopping: leave the message uncommitted
        self.consumer.commit(message=msg, asynchronous=False)

    def run(self) -> None:
        wait_for(self.check_db, "Postgres")
        wait_for(self.check_api, "Inference API")
        wait_for(self.check_kafka, "Kafka")

        self.consumer.subscribe([TOPIC_IMAGES])
        log.info("Consuming %s as group %s", TOPIC_IMAGES, GROUP_ID)
        try:
            while running:
                msg = self.consumer.poll(1.0)
                if msg is None:
                    continue
                if msg.error():
                    if msg.error().code() != KafkaError._PARTITION_EOF:
                        log.error("Kafka error: %s", msg.error())
                    continue
                self.process(msg)
        finally:
            self.consumer.close()
            self.alerts.flush(5)
            self.http.close()
            if self.db is not None:
                self.db.close()
            log.info("Stopped")


def main() -> None:
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    Processor().run()


if __name__ == "__main__":
    main()
