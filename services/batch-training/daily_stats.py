"""Batch layer job: aggregate screenings into daily statistics per center.

Idempotent: recomputes the last N days and upserts into daily_stats.
Usage: python daily_stats.py [--days 7]
"""
import argparse
import logging
import os
import sys

import psycopg

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("daily-stats")

PG_DSN = (
    f"host={os.getenv('POSTGRES_HOST', 'postgres')} "
    f"port={os.getenv('POSTGRES_PORT', '5432')} "
    f"dbname={os.getenv('POSTGRES_DB', 'screening')} "
    f"user={os.getenv('POSTGRES_USER', 'screening')} "
    f"password={os.getenv('POSTGRES_PASSWORD', 'screening')}"
)
TIMEZONE = os.getenv("STATS_TIMEZONE", "Europe/Paris")   # day boundaries in local time

UPSERT_SQL = """
INSERT INTO daily_stats (day, center_id, total, urgent, avg_latency_ms)
SELECT
    (processed_at AT TIME ZONE %(tz)s)::date AS day,
    center_id,
    COUNT(*),
    SUM(is_urgent::int),
    AVG(latency_ms)
FROM screenings
WHERE processed_at >= date_trunc('day', now() AT TIME ZONE %(tz)s) AT TIME ZONE %(tz)s - make_interval(days => %(days)s - 1)
GROUP BY 1, 2
ON CONFLICT (day, center_id) DO UPDATE SET
    total = EXCLUDED.total,
    urgent = EXCLUDED.urgent,
    avg_latency_ms = EXCLUDED.avg_latency_ms
"""

SUMMARY_SQL = """
SELECT day, SUM(total), SUM(urgent), ROUND(AVG(avg_latency_ms)::numeric, 0)
FROM daily_stats
WHERE day >= (now() AT TIME ZONE %(tz)s)::date - (%(days)s - 1)
GROUP BY day ORDER BY day
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=7, help="Number of days to recompute, today included")
    args = parser.parse_args()
    params = {"tz": TIMEZONE, "days": args.days}

    try:
        with psycopg.connect(PG_DSN, connect_timeout=10) as conn:
            rows = conn.execute(UPSERT_SQL, params).rowcount
            summary = conn.execute(SUMMARY_SQL, params).fetchall()
    except psycopg.OperationalError as exc:
        log.error("Database unreachable: %s", exc)
        sys.exit(1)

    log.info("Upserted %d (day, center) rows over the last %d days", rows, args.days)
    for day, total, urgent, latency in summary:
        log.info("%s  screenings %5d  urgent %4d  avg latency %s ms", day, total, urgent, latency)


if __name__ == "__main__":
    main()
