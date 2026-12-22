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


def list_files(prefix, bucket, suffix=".parquet"):

    """Sorted names of the objects under prefix carrying the given suffix.

    Sorted because medallion paths embed ISO dates, so lexicographic order is
    chronological order — stages rely on this to pick the oldest pending file.
    """
    return sorted(
        blob.name
        for blob in bucket.list_blobs(prefix=prefix)
        if blob.name.endswith(suffix)
    )


def get_watermark(file_path, bucket):

    """Read a {'queried_through': date-string} watermark object.

    Returns the date string, or None when the watermark does not exist yet
    (stage starting from scratch). The schema is a shared convention across
    medallion stages; the path itself is stage-specific and stays with the
    caller.
    """
    if not bucket.blob(file_path).exists():
        return None
    return get_json_data(file_path, bucket)["queried_through"]


def write_watermark(file_path, queried_through, bucket):

    """Write a {'queried_through': date-string} watermark object."""
    write_json_data({"queried_through": queried_through}, file_path, bucket)