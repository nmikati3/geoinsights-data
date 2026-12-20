import logging
import re
from datetime import date

from geoinsights_data.storage.cloud_storage import (
    get_json_data,
    get_parquet_data,
    write_json_data,
)

logger = logging.getLogger(__name__)

# Output stage of this pipeline step. Owns its progress marker: the watermark
# lives inside the stage directory and advances only after that stage's write
# succeeded, so it marks the stage's completion through a given date.
PREPROCESSED_STAGE = '1_preprocessed'

# Bronze layout: bronze/{domain}/run_date={day}/raw_events_{start}_{end}.parquet
_BRONZE_PATH_RE = re.compile(
    r'run_date=(\d{4}-\d{2}-\d{2})/raw_events_(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})\.parquet$'
)
_RUN_DATE_RE = re.compile(r'run_date=(\d{4}-\d{2}-\d{2})')


def list_bronze_files(domain, bucket):

    prefix = f'bronze/{domain}/'
    return sorted(
        blob.name
        for blob in bucket.list_blobs(prefix=prefix)
        if blob.name.endswith('.parquet')
    )


def parse_bronze_path(path):

    """(run_date, start, end) from a bronze path, or None if it does not match
    the bronze layout. The day key and window are needed to file the silver
    output next to its source file."""
    match = _BRONZE_PATH_RE.search(path)
    if not match:
        return None
    return match.group(1), match.group(2), match.group(3)


def _file_end_date(path):

    parsed = parse_bronze_path(path)
    if parsed:
        return date.fromisoformat(parsed[2])
    match = _RUN_DATE_RE.search(path)
    if match:
        return date.fromisoformat(match.group(1))
    return None


def silver_watermark_path(domain):

    # How far bronze has been consumed by silver. Lives inside the stage
    # directory: it advances only after the stage's writes succeeded, so it
    # marks that stage's completion through a given date.
    return f'silver/{domain}/{PREPROCESSED_STAGE}/watermark.json'


def translation_cache_path(domain):

    """GCS object holding this domain's translation cache (content hash ->
    translated URL), so re-runs and URLs repeated across days are not
    re-billed by the Translation API. One object per domain: each Cloud Run
    task owns a single domain, so concurrent tasks never write the same
    object."""
    return f'silver/{domain}/{PREPROCESSED_STAGE}/translation_cache.json'


def get_silver_watermark(domain, bucket):

    path = silver_watermark_path(domain)
    if not bucket.blob(path).exists():
        logger.info("No silver watermark at gs://*/%s; starting from scratch", path)
        return None
    return get_json_data(path, bucket)['queried_through']


def write_silver_watermark(domain, queried_through, bucket):

    write_json_data({'queried_through': queried_through}, silver_watermark_path(domain), bucket)
    logger.info("Silver watermark for %s advanced to %s", domain, queried_through)


def new_bronze_files(domain, bucket, watermark):

    """Bronze files past the watermark — the recent ones to process."""
    paths = list_bronze_files(domain, bucket)
    if watermark is None:
        return paths

    marked = date.fromisoformat(watermark)
    new_paths = []
    for path in paths:
        end_date = _file_end_date(path)
        if end_date is None:
            new_paths.append(path)
        elif end_date > marked:
            new_paths.append(path)
    return new_paths


def load_bronze_file(path, bucket):

    """Load one bronze file, deduped within the file — the within-day dedup:
    record_id (the GDELT primary key) first, then url. Cross-day dedup is
    deliberately not done here; it happens once, before clustering, where a
    global view is actually required."""
    data = get_parquet_data(path, bucket)
    unique = data.drop_duplicates(subset=['record_id']).reset_index(drop=True)
    unique = unique.drop_duplicates(subset=['url']).reset_index(drop=True)
    logger.info(
        "Loaded %s row(s) from %s; %s unique after within-file dedupe",
        len(data), path, len(unique),
    )
    return unique


def silver_daily_path(domain, run_date, start, end):

    """One silver file per bronze file, in the matching daily partition —
    mirrors the bronze layout, so each day is append-only and independently
    re-runnable (re-processing a day overwrites the same object)."""
    return (
        f'silver/{domain}/{PREPROCESSED_STAGE}/run_date={run_date}'
        f'/preprocessed_events_{start}_{end}.parquet'
    )
