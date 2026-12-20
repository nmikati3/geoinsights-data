import logging
import os
import sys

from geoinsights_data.silver.preprocess.collect import (
    get_silver_watermark,
    load_bronze_file,
    new_bronze_files,
    parse_bronze_path,
    silver_daily_path,
    translation_cache_path,
    write_silver_watermark,
)
from geoinsights_data.silver.preprocess.translate import translate_dataset
from geoinsights_data.silver.preprocess.preprocess import preprocess_gdelt
from geoinsights_data.storage.cloud_storage import get_bucket, write_parquet_data

logger = logging.getLogger(__name__)

# One silver task per domain, mirroring the bronze CLOUD_RUN_TASK_INDEX layout.
DOMAINS = ('cyber', 'military_aid', 'military_offensive', 'sanctions', 'summits')


def process_domain(domain, bucket):

    watermark = get_silver_watermark(domain, bucket)
    paths = new_bronze_files(domain, bucket, watermark)
    if not paths:
        logger.info("No new bronze data for %s (watermark %s); nothing to preprocess", domain, watermark)
        return

    # One bronze file per run: the oldest pending one
    target = None
    for path in paths:
        if parse_bronze_path(path) is None:
            logger.error("Unrecognized bronze path %s; skipping (will retry next run)", path)
            continue
        target = path
        break

    if target is None:
        logger.info("No parseable bronze file for %s; nothing to preprocess", domain)
        return

    run_date, start, end = parse_bronze_path(target)

    data = load_bronze_file(target, bucket)
    if len(data) > 0:
        preprocessed = preprocess_gdelt(data)
        translated = translate_dataset(
            preprocessed,
            bucket=bucket,
            cache_path=translation_cache_path(domain),
        )
        destination = silver_daily_path(domain, run_date, start, end)
        write_parquet_data(translated, destination, bucket)
        logger.info("Wrote %s preprocessed, translated row(s) to gs://*/%s", len(translated), destination)

    # Advance the watermark over the file just processed, and only after its
    # write succeeded, so a failed run re-processes the same file on the next
    # run (writes overwrite, so re-processing is safe). The remaining pending
    # files are picked up one per run until the queue is drained.
    write_silver_watermark(domain, end, bucket)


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
        domain = DOMAINS[task_index]
    except (IndexError, ValueError):
        logger.error(
            "CLOUD_RUN_TASK_INDEX must be an integer from 0 to %s, got %r",
            len(DOMAINS) - 1,
            task_index,
        )
        raise ValueError(
            f"CLOUD_RUN_TASK_INDEX must be an integer from 0 to {len(DOMAINS) - 1}"
        ) from None

    logger.info("Task %s starting %s", task_index, domain)
    process_domain(domain, get_bucket())
    logger.info("Task %s finished %s", task_index, domain)


if __name__ == "__main__":
    main()
