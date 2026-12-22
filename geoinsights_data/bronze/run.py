from geoinsights_data.storage.cloud_storage import (
    get_bucket,
    get_watermark,
    write_watermark,
)
import logging
import os
import sys
from datetime import datetime, timedelta, timezone
from geoinsights_data.bronze.gdelt import query_gdelt

logger = logging.getLogger(__name__)

# Each run queries from the watermark through this many days, then advances the watermark to that end.
WINDOW_DAYS = 2

# Cloud Run task index 0–4. Keyword files live in geoinsights_data/domains.
DOMAINS = (
    ('bronze/cyber', 'cyber_keywords.yaml'),
    ('bronze/military_aid', 'military_aid_keywords.yaml'),
    ('bronze/military_offensive', 'military_offensive_keywords.yaml'),
    ('bronze/sanctions', 'sanctions_keywords.yaml'),
    ('bronze/summits', 'summits_keywords.yaml'),
)


def collect(directory,yaml_path):

    bucket = get_bucket()
    watermark_path = f'{directory}/watermark.json'
    watermark = get_watermark(watermark_path, bucket)
    if watermark is None:
        raise ValueError(
            f"No watermark at gs://{bucket.name}/{watermark_path}; seed it before the first run"
        )
    queried_through = datetime.fromisoformat(watermark).date()
    today = datetime.now(timezone.utc).date()
    start_date = queried_through
    end_date = min(start_date + timedelta(days=WINDOW_DAYS), today)
    if end_date < start_date:
        logger.info("Watermark %s is already at %s; nothing to query", queried_through, today)
        return

    destination_path = (
        f'{directory}/run_date={today.isoformat()}/'
        f'raw_events_{start_date.isoformat()}_{end_date.isoformat()}.parquet'
    )
    logger.info(
        "Collecting %s from %s through %s into gs://%s/%s",
        directory,
        start_date.isoformat(),
        end_date.isoformat(),
        bucket.name,
        destination_path,
    )
    query_gdelt(yaml_path,start_date,destination_path,end_date)

    write_watermark(watermark_path, end_date.isoformat(), bucket)
    logger.info("Updated gs://%s/%s to %s", bucket.name, watermark_path, end_date.isoformat())


def main():

    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stdout,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    task_index = os.environ.get("CLOUD_RUN_TASK_INDEX")
    if task_index is None:
        logger.error("CLOUD_RUN_TASK_INDEX is not set")
        raise ValueError("CLOUD_RUN_TASK_INDEX is not set")

    try:
        task_index = int(task_index)
        if task_index < 0:
            raise IndexError
        directory, yaml_path = DOMAINS[task_index]
    except (IndexError, ValueError):
        logger.error(
            "CLOUD_RUN_TASK_INDEX must be an integer from 0 to %s, got %r",
            len(DOMAINS) - 1,
            task_index,
        )
        raise ValueError(
            f"CLOUD_RUN_TASK_INDEX must be an integer from 0 to {len(DOMAINS) - 1}"
        ) from None

    logger.info("Task %s starting %s", task_index, directory)
    collect(directory,yaml_path)
    logger.info("Task %s finished %s", task_index, directory)


if __name__ == "__main__":
    main()
