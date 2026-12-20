import json
import yaml
import pandas as pd
import os
from google.cloud import storage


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


def get_json_data(file_path,bucket):

    blob = bucket.blob(file_path)

    with blob.open("r") as f:
        return json.load(f)


def write_json_data(data,file_path,bucket):

    blob = bucket.blob(file_path)

    with blob.open("w") as f:
        json.dump(data, f)


def get_parquet_data(file_path,bucket):

    blob = bucket.blob(file_path)

    with blob.open("rb") as f:
      df = pd.read_parquet(f)

    return df


def write_parquet_data(data,file_path,bucket):

    blob = bucket.blob(file_path)

    with blob.open("wb") as f:
        data.to_parquet(f, index=False)