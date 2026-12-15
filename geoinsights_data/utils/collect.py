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


def concatenate_data(data_1,data_2):

  return pd.concat([data_1,data_2]).reset_index(drop=True)


def get_to_be_processed_data(already_collected,new_data,column_to_join_on):

    new_data['date'] = pd.to_datetime(new_data['date'],format='ISO8601')
    already_collected['date'] = pd.to_datetime(already_collected['date'],format='ISO8601')

    if len(already_collected) > 0:
        to_be_processed_df = pd.merge(new_data,already_collected[[column_to_join_on]].drop_duplicates(),how='outer',on=column_to_join_on,indicator=True)
        to_be_processed_df = to_be_processed_df[to_be_processed_df['_merge'] == 'left_only'].drop(columns=['_merge']).reset_index(drop=True)
        to_be_processed_df = to_be_processed_df[to_be_processed_df['date'] >= already_collected['date'].max() - pd.Timedelta(days=7)].reset_index(drop=True)
    else:
        to_be_processed_df = new_data.copy(deep=True)

    return to_be_processed_df

