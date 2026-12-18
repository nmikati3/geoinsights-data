import pandas as pd
from google.cloud import bigquery
from datetime import datetime, timezone
from pathlib import Path
import logging
import os
import re
import yaml
from geoinsights_data.storage.cloud_storage import get_bucket

logger = logging.getLogger(__name__)

_DOMAINS_DIR = Path(__file__).resolve().parent.parent / "domains"


def _regex_literal(keyword):
    if not isinstance(keyword, str) or keyword == "":
        raise ValueError("GDELT keywords must be non-empty strings")
    return re.escape(keyword)


def generate_keyword_filters(keywords):

    filters = []
    parameters = []
    for words in keywords.values():
        if not words:
            continue
        name = f"keywords_{len(parameters)}"
        pattern = "|".join(_regex_literal(word) for word in words)
        filters.append(f"REGEXP_CONTAINS(LOWER(DocumentIdentifier), @{name})")
        parameters.append(bigquery.ScalarQueryParameter(name, "STRING", pattern))

    if not filters:
        raise ValueError("GDELT keyword file has no keywords")

    return filters, parameters


def _day_timestamp(day):
    day = pd.Timestamp(day)
    if pd.isna(day):
        raise ValueError("query date is missing")
    return datetime(int(day.year), int(day.month), int(day.day), tzinfo=timezone.utc)


def query_gdelt(yaml_path,start_date,destination_path,end_date=None):

    keyword_path = _DOMAINS_DIR / Path(yaml_path).name
    logger.info("Reading GDELT keywords from %s", keyword_path)
    with keyword_path.open() as f:
        data = yaml.safe_load(f)

    # Access the keywords
    keywords = data.get('keywords', {})
    filters, keyword_parameters = generate_keyword_filters(keywords)
    logger.info("Built %s GDELT keyword filter(s)", len(filters))

    query = f"""
SELECT
    DATE AS date
    , GKGRECORDID AS record_id
    , LOWER(DocumentIdentifier) AS url
    , SourceCommonName AS source_url
FROM `gdelt-bq.gdeltv2.gkg_partitioned`
WHERE
    (
      {' OR '.join(filters)}
    )
   AND DocumentIdentifier != ''
   AND DocumentIdentifier IS NOT NULL
   AND TIMESTAMP_TRUNC(_PARTITIONTIME, DAY) >= @start_date
   AND TIMESTAMP_TRUNC(_PARTITIONTIME, DAY) <= @end_date
"""
    
    # Use Application Default Credentials (service account will be automatically detected)
    bucket = get_bucket()
    project_id = os.environ.get("PROJECT_ID")
    bq_client = bigquery.Client(project=project_id)
    if end_date is None:
        raise ValueError("end_date is missing")

    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            *keyword_parameters,
            bigquery.ScalarQueryParameter("start_date", "TIMESTAMP", _day_timestamp(start_date)),
            bigquery.ScalarQueryParameter("end_date", "TIMESTAMP", _day_timestamp(end_date)),
        ]
    )

    query_job = bq_client.query(query, job_config=job_config)
    logger.info("BigQuery query job %s started", query_job.job_id)
    query_job.result()
    logger.info(
        "BigQuery query job %s finished, bytes processed %s",
        query_job.job_id,
        query_job.total_bytes_processed,
    )

    # BigQuery writes the temp result table straight to GCS. One file is limited to 1 GB.
    output_uri = f"gs://{bucket.name}/{destination_path}"
    extract_job = bq_client.extract_table(
        query_job.destination,
        output_uri,
        location=query_job.location,
        job_config=bigquery.ExtractJobConfig(
            destination_format=bigquery.DestinationFormat.PARQUET,
        ),
    )
    logger.info("BigQuery extract job %s started for %s", extract_job.job_id, output_uri)
    extract_job.result()
    logger.info("BigQuery extract job %s wrote %s", extract_job.job_id, output_uri)


def preprocess_gdelt(data):

    data['date'] = pd.to_datetime(data['date'].astype(str).str[:4] + '-' + data['date'].astype(str).str[4:6] + '-' + data['date'].astype(str).str[6:8])
    data['preprocessed_url'] = data['url'].apply(lambda x: ' '.join(re.split(r'[!"#$%&\'()*+,-./:;<=>?@\[\\\]^_`{|}~]', max(x.split('/'), key=len))))

    data = data[data['date'] <= pd.Timestamp.now()]
    data = data.drop_duplicates(subset=['url']).reset_index(drop=True)

    return data