"""Cloud Run entrypoint for classifier training.

Run manually when a domain's labeled data changes — training is an offline
event, never part of the data pipeline. Configuration comes from args with
env-var fallbacks, so the same image works locally and as a Cloud Run job.
Locally, variables can also come from a .env file (see .env.example; real
environment variables take precedence over .env values):

  cp .env.example .env    # fill in BUCKET_NAME and MISTRAL_API_KEY
  python3 -m geoinsights_data.training.run \
      --domain cyber \
      --training-data-path classification_models_training/cyber/training_data/v0.csv
  # optional flag, append to the command above if needed:
  #   --cv-folds 5

The label and text columns are set per domain in
geoinsights_data/domains/__init__.py (LABEL_COLUMNS, TEXT_COLUMNS) — no flags
needed. Env equivalents: DOMAIN, TRAINING_DATA_PATH, CV_FOLDS.
Run from the repo root locally (the -m form puts the repo root on sys.path so
the `geoinsights_data` imports resolve, and load_dotenv() finds the .env
there). As a Cloud Run job, override the container command with this module
and pass the args (or set the env vars).
"""

import argparse
import logging
import os
import sys

from dotenv import find_dotenv, load_dotenv

from geoinsights_data.domains import DOMAINS, LABEL_COLUMNS, TEXT_COLUMNS
from geoinsights_data.storage.cloud_storage import get_bucket
from geoinsights_data.training.train import CV_FOLDS, train_classifier

logger = logging.getLogger(__name__)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Train a domain classifier.')
    parser.add_argument('--domain', default=os.environ.get('DOMAIN'), choices=DOMAINS)
    parser.add_argument('--training-data-path', default=os.environ.get('TRAINING_DATA_PATH'))
    parser.add_argument('--cv-folds', type=int, default=int(os.environ.get('CV_FOLDS', CV_FOLDS)))
    args = parser.parse_args(argv)

    if not args.domain:
        parser.error('--domain (or env DOMAIN) is required')
    if not args.training_data_path:
        parser.error('--training-data-path (or env TRAINING_DATA_PATH) is required')
    return args


def main(argv=None):
    # Load .env for local runs, searching up from the current directory (the
    # repo root, per the usage above). usecwd=True because python-dotenv's
    # default frame-based discovery misfires under `python -m`. No-op in
    # Cloud Run: real env vars are already set and take precedence
    # (override=False). Must run before parse_args, which reads env vars as
    # argument defaults.
    load_dotenv(find_dotenv(usecwd=True))
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stdout,
        format='%(asctime)s %(levelname)s %(name)s %(message)s',
    )
    args = parse_args(argv)
    label_column = LABEL_COLUMNS[args.domain]
    text_column = TEXT_COLUMNS[args.domain]
    logger.info(
        'Training %s classifier from %s (cv=%s, label=%s, text=%s)',
        args.domain, args.training_data_path, args.cv_folds, label_column, text_column,
    )
    metadata = train_classifier(
        args.training_data_path,
        args.domain,
        get_bucket(),
        label_column=label_column,
        text_column=text_column,
        cv_folds=args.cv_folds,
    )
    logger.info('Finished training %s: %s', args.domain, metadata['cv'])


if __name__ == '__main__':
    main()
