"""Stage-2 (classification) path and watermark helpers.

Mirrors silver/preprocess/collect.py: the classification stage consumes
silver/1_preprocessed files oldest-first, one per run, and tracks its
progress with its own watermark inside its own stage directory, advancing
only after its writes succeeded.
"""

import logging
import re
from datetime import date

from geoinsights_data.storage.cloud_storage import (
    get_watermark,
    list_files,
    write_watermark,
)

logger = logging.getLogger(__name__)

PREPROCESSED_STAGE = '1_preprocessed'
CLASSIFIED_STAGE = '2_classified'

_PREPROCESSED_PATH_RE = re.compile(
    r'run_date=(\d{4}-\d{2}-\d{2})/preprocessed_events_(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})\.parquet$'
)


def list_preprocessed_files(domain, bucket):
    return list_files(f'silver/{domain}/{PREPROCESSED_STAGE}/', bucket)


def parse_preprocessed_path(path):
    
    """(run_date, start, end) from a stage-1 path, or None if it does not match the stage-1 layout."""

    match = _PREPROCESSED_PATH_RE.search(path)
    if not match:
        return None
    
    return match.group(1), match.group(2), match.group(3)


def _file_end_date(path):
    parsed = parse_preprocessed_path(path)
    if parsed:
        return date.fromisoformat(parsed[2])
    return None


def new_preprocessed_files(domain, bucket, watermark):

    """Stage-1 files past the classification watermark, oldest first.
    Unparseable paths are kept so they are retried (and reported) next run."""

    paths = list_preprocessed_files(domain, bucket)
    if watermark is None:
        return paths
    
    marked = date.fromisoformat(watermark)
    new_paths = []
    for path in paths:
        end_date = _file_end_date(path)
        if end_date is None or end_date > marked:
            new_paths.append(path)

    return new_paths


def classified_watermark_path(domain):
    return f'silver/{domain}/{CLASSIFIED_STAGE}/watermark.json'


def get_classified_watermark(domain, bucket):

    path = classified_watermark_path(domain)
    watermark = get_watermark(path, bucket)

    if watermark is None:
        logger.info('No classification watermark at gs://*/%s; starting from scratch', path)
        
    return watermark


def write_classified_watermark(domain, queried_through, bucket):
    write_watermark(classified_watermark_path(domain), queried_through, bucket)
    logger.info('Classification watermark for %s advanced to %s', domain, queried_through)


def classified_daily_path(domain, run_date, start, end):
    """One classified file per preprocessed file, in the matching daily
    partition — mirrors the stage-1 layout, so each day is append-only and
    independently re-runnable (re-processing a day overwrites the same
    object)."""
    return (
        f'silver/{domain}/{CLASSIFIED_STAGE}/run_date={run_date}'
        f'/classified_events_{start}_{end}.parquet'
    )
