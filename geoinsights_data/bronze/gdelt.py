import pandas as pd
from google.cloud import bigquery
import os
import re
from geoinsights_data.storage.cloud_storage import get_bucket, get_yaml_data


def generate_keyword_filters(keywords):

    filters = [
        f"""REGEXP_CONTAINS(LOWER(DocumentIdentifier), r'({'|'.join(keywords[language])})')""" for language in list(keywords.keys())
    ]

    return filters


def query_gdelt(yaml_path,start_date):

    bucket = get_bucket()
    data = get_yaml_data(yaml_path,bucket)

    # Access the keywords
    keywords = data.get('keywords', {})
    filters = generate_keyword_filters(keywords)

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
   AND TIMESTAMP_TRUNC(_PARTITIONTIME, DAY) >= TIMESTAMP("{str(start_date)[:10]}")
""" #+ additional_filters
    
    # Use Application Default Credentials (service account will be automatically detected)
    project_id = os.environ.get("PROJECT_ID")
    bq_client = bigquery.Client(project=project_id)

    query_job = bq_client.query(query)

    return query_job.to_dataframe()


def preprocess_gdelt(data):

    data['date'] = pd.to_datetime(data['date'].astype(str).str[:4] + '-' + data['date'].astype(str).str[4:6] + '-' + data['date'].astype(str).str[6:8])
    data['preprocessed_url'] = data['url'].apply(lambda x: ' '.join(re.split(r'[!"#$%&\'()*+,-./:;<=>?@\[\\\]^_`{|}~]', max(x.split('/'), key=len))))

    data = data[data['date'] <= pd.Timestamp.now()]
    data = data.drop_duplicates(subset=['url']).reset_index(drop=True)

    return data