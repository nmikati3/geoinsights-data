import pandas as pd
from google.cloud import storage, bigquery
import os
import pycountry
import re
import yaml
import json


def get_bucket():
    
    bucket_name = os.environ.get("BUCKET_NAME")
    
    # Use Application Default Credentials (service account will be automatically detected)
    client = storage.Client()
    bucket = client.bucket(bucket_name)

    return bucket


def get_csv_data(file_path,bucket):

  blob = bucket.blob(file_path)

  with blob.open("r") as f:
    data = pd.read_csv(f)

  return data


def get_yaml_data(file_path,bucket):

  blob = bucket.blob(file_path)

  with blob.open("r") as f:
    data = yaml.safe_load(f)

  return data


def write_csv_data(data,file_path,bucket):

    blob = bucket.blob(file_path)

    with blob.open("w") as f:
        data.to_csv(f, index=False)


def write_parquet_data(data,file_path,bucket):

    blob = bucket.blob(file_path)

    with blob.open("wb") as f:
        data.to_parquet(f, index=False)


def write_json_data(data,file_path,bucket):

    for col in data.columns:
        data[col] = data[col].astype(str)

    data_json = data.to_dict(orient='records')

    blob = bucket.blob(file_path)

    with blob.open("w",encoding='utf-8') as f:
        json.dump(data_json, f, indent=2, ensure_ascii=False)


def transfer_csv_data(source_file_path,target_file_path,bucket):

    data = get_csv_data(source_file_path,bucket)

    write_csv_data(data,target_file_path,bucket)


def clean_for_api_and_write_as_json(base_url,bucket,data):

    write_json_data(data,base_url,bucket)

    data['incident_start_date'] = pd.to_datetime(data['incident_start_date'].astype(str).str[:10])

    if 'report_start_date' in data.columns:
        data['report_start_date'] = pd.to_datetime(data['report_start_date'].astype(str).str[:10])

        past_14_days_data = data[data['report_start_date'] >= pd.Timestamp.now() - pd.Timedelta(days=14)]
        past_1_year_data = data[data['report_start_date'] >= pd.Timestamp.now() - pd.Timedelta(days=1*365)]
        past_2_years_data = data[data['report_start_date'] >= pd.Timestamp.now() - pd.Timedelta(days=2*365)]
        past_5_years_data = data[data['report_start_date'] >= pd.Timestamp.now() - pd.Timedelta(days=5*365)]

    else:
        past_14_days_data = data[data['incident_start_date'] >= pd.Timestamp.now() - pd.Timedelta(days=14)]
        past_1_year_data = data[data['incident_start_date'] >= pd.Timestamp.now() - pd.Timedelta(days=1*365)]
        past_2_years_data = data[data['incident_start_date'] >= pd.Timestamp.now() - pd.Timedelta(days=2*365)]
        past_5_years_data = data[data['incident_start_date'] >= pd.Timestamp.now() - pd.Timedelta(days=5*365)]

    write_json_data(past_14_days_data,base_url.replace('.json','_past_14_days.json'),bucket)
    write_json_data(past_1_year_data,base_url.replace('.json','_past_1_year.json'),bucket)
    write_json_data(past_2_years_data,base_url.replace('.json','_past_2_years.json'),bucket)
    write_json_data(past_5_years_data,base_url.replace('.json','_past_5_years.json'),bucket)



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


def query_data(yaml_path,start_date):

    bucket = get_bucket()
    
    keywords = get_yaml_data(yaml_path,bucket)

    keywords = sum(list(keywords['keywords'].values()),[])

    urls1 = get_csv_data('sources/urls1.csv',bucket)
    urls2 = get_csv_data('sources/urls2.csv',bucket)
    urls3 = get_csv_data('sources/urls3.csv',bucket)
    urls4 = get_csv_data('sources/urls4.csv',bucket)
    urls5 = get_csv_data('sources/urls5.csv',bucket)
    urls6 = get_csv_data('sources/urls6.csv',bucket)
    urls7 = get_csv_data('sources/urls7.csv',bucket)
    urls8 = get_csv_data('sources/urls8.csv',bucket)
    urls9 = get_csv_data('sources/urls9.csv',bucket)
    urls10 = get_csv_data('sources/urls10.csv',bucket)

    data = pd.concat(
        [urls1,urls2,urls3,urls4,urls5,urls6,urls7,urls8,urls9,urls10]
    )
    
    data['collection_date'] = pd.to_datetime(data['collection_date'])

    data = data.sort_values('collection_date').drop_duplicates(subset=['url'],keep='first').reset_index(drop=True)

    data = data[data['collection_date'] >= pd.to_datetime(start_date)]
    data = data[data['url'].apply(lambda x: any([keyword in x for keyword in keywords]))].reset_index(drop=True)

    data['record_id'] = ''

    data = data.rename(columns={
        'collection_date':'date',
        'source':'source_url'
    })

    data = data[['date','record_id','url','source_url']]

    return data


def preprocess(data):

    data['preprocessed_url'] = data['url'].apply(lambda x: ' '.join(re.split(r'[!"#$%&\'()*+,-./:;<=>?@\[\\\]^_`{|}~]', max(x.split('/'), key=len))))
    data = data.drop_duplicates(subset=['url']).reset_index(drop=True)

    return data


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


def get_countries():

    countries = [country.name for country in pycountry.countries]

    to_replace = {
        'Åland Islands':'Finland',
        'American Samoa':'United States',
        'French Southern Territories':'France',
        'Bonaire, Sint Eustatius and Saba':'Netherlands',
        'Saint Barthélemy':'France',
        'Bolivia, Plurinational State of':'Bolivia',
        'Brunei Darussalam':'Brunei',
        'Bouvet Island':'Norway',
        'Cocos (Keeling) Islands':'Australia',
        'Curaçao':'Netherlands',
        'Christmas Island':'Australia',
        'Cayman Islands':'United Kingdom',
        'Falkland Islands (Malvinas)':'United Kingdom',
        'Micronesia, Federated States of':'Micronesia',
        'Guernsey':'United Kingdom',
        'Gibraltar':'United Kingdom',
        'Guadeloupe':'France',
        'French Guiana':'France',
        'Guam':'United States',
        'Hong Kong':'China',
        'Heard Island and McDonald Islands':'Australia',
        'Isle of Man':'United Kingdom',
        'British Indian Ocean Territory':'United Kingdom',
        'Iran, Islamic Republic of':'Iran',
        'Jersey':'United Kingdom',
        'Korea, Republic of':'South Korea',
        "Lao People's Democratic Republic":'Lao',
        'Saint Martin (French part)':'France',
        'Moldova, Republic of':'Moldova',
        'Northern Mariana Islands':'United States',
        'Montserrat':'United Kingdom',
        'Martinique':'France',
        'Mayotte':'France',
        'New Caledonia':'France',
        'Norfolk Island':'Australia',
        'Niue':'New Zealand',
        'Pitcairn':'United Kingdom',
        "Korea, Democratic People's Republic of":'North Korea',
        'Palestine, State of':'Palestine',
        'French Polynesia':'France',
        'Réunion':'France',
        'Russian Federation':'Russia',
        'South Georgia and the South Sandwich Islands':'United Kingdom',
        'Saint Helena, Ascension and Tristan da Cunha':'United Kingdom',
        'Svalbard and Jan Mayen':'Norway',
        'Saint Pierre and Miquelon':'France',
        'Sint Maarten (Dutch part)':'Netherlands',
        'Syrian Arab Republic':'Syria',
        'Tokelau':'New Zealand',
        'Türkiye':'Turkey',
        'Taiwan, Province of China':'Taiwan',
        'Tanzania, United Republic of':'Tanzania',
        'United States Minor Outlying Islands':'United States',
        'Holy See (Vatican City State)':'Vatican',
        'Venezuela, Bolivarian Republic of':'Venezuela',
        'Virgin Islands, British':'United Kingdom',
        'Virgin Islands, U.S.':'United States',
        'Turks and Caicos Islands':'United Kingdom',
        'Cook Islands':'New Zealand',
    }

    countries = list(set([to_replace[country] if country in to_replace.keys() else country for country in countries])) + ['European Union', 'NATO']

    return countries


def get_european_union_countries():

    eu_countries = [
        'Austria',
        'Belgium',
        'Bulgaria',
        'Croatia',
        'Cyprus',
        'Czechia',
        'Denmark',
        'Estonia',
        'Finland',
        'France',
        'Germany',
        'Greece',
        'Hungary',
        'Ireland',
        'Italy',
        'Latvia',
        'Lithuania',
        'Luxembourg',
        'Malta',
        'Netherlands',
        'Poland',
        'Portugal',
        'Romania',
        'Slovakia',
        'Slovenia',
        'Spain',
        'Sweden'
    ]

    return eu_countries

