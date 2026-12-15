from geoinsights_data.storage.cloud_storage import (
    get_bucket,
    get_csv_data,
    write_csv_data
)
import os
import pandas as pd
from geoinsights_data.bronze.gdelt import query_gdelt, preprocess_gdelt
from geoinsights_data.utils.collect import concatenate_data
from geoinsights_data.storage.cloud_storage import write_csv_data


def collect(file_path,yaml_path):

    bucket = get_bucket()
    already_collected = get_csv_data(file_path,bucket)

    start_date = pd.to_datetime(already_collected['date'],format='ISO8601').max()

    gdelt_data = query_gdelt(yaml_path,start_date)
    gdelt_data = preprocess_gdelt(gdelt_data)

    data = concatenate_data(already_collected,gdelt_data)

    write_csv_data(data,file_path,bucket)


def main():
    task_index = int(os.environ.get("CLOUD_RUN_TASK_INDEX", 0))

    if task_index == 0:

        collect(
            file_path='bronze/events/cyber.csv',
            yaml_path='domains/cyber_keywords.yaml'
        )

    elif task_index == 1:

        collect(
            file_path='bronze/events/military_aid.csv',
            yaml_path='domains/military_aid_keywords.yaml'
        )

    elif task_index == 2:

        collect(
            file_path='bronze/events/military_offensive.csv',
            yaml_path='domains/military_offensive_keywords.yaml'
        )

    elif task_index == 3:

        collect(
            file_path='bronze/events/sanctions.csv',
            yaml_path='domains/sanctions_keywords.yaml'
        )

    elif task_index == 4:

        collect(
            file_path='bronze/events/summits.csv',
            yaml_path='domains/summits_keywords.yaml'
        )

if __name__ == "__main__":
    main()