"""Cloud Run entrypoint for the silver classification stage (stage 2).

One task per domain, mirroring the bronze/preprocess CLOUD_RUN_TASK_INDEX
layout (task index i runs DOMAINS[i]). Each run classifies the oldest
unprocessed silver/1_preprocessed file for its domain into
silver/2_classified, advancing the stage's own watermark only after the
write succeeded, so a failed run re-processes the same file next run.

The model version is pinned per domain in geoinsights_data/domains/__init__.py
(MODEL_VERSIONS) and read by silver/classify/classify.py.
"""

import logging
import os
import sys

from geoinsights_data.domains import DOMAINS
from geoinsights_data.silver.classify.classify import classify_file
from geoinsights_data.silver.classify.collect import (
    classified_daily_path,
    get_classified_watermark,
    new_preprocessed_files,
    parse_preprocessed_path,
    write_classified_watermark,
)
from geoinsights_data.storage.cloud_storage import get_bucket

logger = logging.getLogger(__name__)


def process_domain(domain, bucket):

    watermark = get_classified_watermark(domain, bucket)
    paths = new_preprocessed_files(domain, bucket, watermark)
    if not paths:
        logger.info(
            'No new preprocessed data for %s (watermark %s); nothing to classify',
            domain, watermark,
        )
        return

    # One stage-1 file per run: the oldest pending one
    target = None
    for path in paths:
        if parse_preprocessed_path(path) is None:
            logger.error('Unrecognized preprocessed path %s; skipping (will retry next run)', path)
            continue
        target = path
        break

    if target is None:
        logger.info('No parseable preprocessed file for %s; nothing to classify', domain)
        return

    run_date, start, end = parse_preprocessed_path(target)
    destination = classified_daily_path(domain, run_date, start, end)
    classified = classify_file(target, destination, domain, bucket)
    logger.info('Wrote %s classified row(s) to gs://*/%s', len(classified), destination)

    # Advance the watermark over the file just processed, and only after its
    # write succeeded, so a failed run re-processes the same file on the next
    # run (writes overwrite, so re-processing is safe).
    write_classified_watermark(domain, end, bucket)


def main():

    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stdout,
        format='%(asctime)s %(levelname)s %(name)s %(message)s',
    )

    task_index = os.environ.get('CLOUD_RUN_TASK_INDEX')
    if task_index is None:
        logger.error('CLOUD_RUN_TASK_INDEX is not set')
        raise ValueError('CLOUD_RUN_TASK_INDEX is not set')

    try:
        task_index = int(task_index)
        if task_index < 0:
            raise IndexError
        domain = DOMAINS[task_index]
    except (IndexError, ValueError):
        logger.error(
            'CLOUD_RUN_TASK_INDEX must be an integer from 0 to %s, got %r',
            len(DOMAINS) - 1,
            task_index,
        )
        raise ValueError(
            f'CLOUD_RUN_TASK_INDEX must be an integer from 0 to {len(DOMAINS) - 1}'
        ) from None

    logger.info('Task %s starting %s', task_index, domain)
    process_domain(domain, get_bucket())
    logger.info('Task %s finished %s', task_index, domain)


if __name__ == '__main__':
    main()
