from geoinsights_data.reference import COUNTRIES
from geoinsights_data.storage.cloud_storage import (
    get_bucket,
    get_csv_data
)
from geoinsights_data.utils.pipeline_func import run_pipeline
import os

def main():
    task_index = int(os.environ.get("CLOUD_RUN_TASK_INDEX", 0))

    if task_index == 0:

        from geoinsights_data.domains.cyber_prompts import (
            LLM_CLASSIFY_ARTICLE_SYSTEM_PROMPT,
            SUMMARIZE_ARTICLE_SYSTEM_PROMPT,
            LABEL_COUNTRIES_IN_ARTICLE_SYSTEM_PROMPT,
            INCIDENT_SUMMARY_SYSTEM_PROMPT
        )

        columns_countries = {
            "attacking_countries": {
                "column_type":"list",
                "reference_labels":COUNTRIES,
                "matching_type":"fuzzy",
                "threshold":0.7
            },
            "targeted_countries": {
                "column_type":"list",
                "reference_labels":COUNTRIES,
                "matching_type":"fuzzy",
                "threshold":0.7
            }
        }

        incident_columns_list_to_list = [
            'cleaned_attacking_countries',
            'cleaned_targeted_countries',
        ]

        incident_columns_string_to_list = []

        incident_columns_added = []

        labels = [
            {
                'system_prompt':LABEL_COUNTRIES_IN_ARTICLE_SYSTEM_PROMPT,
                'columns':columns_countries,
                'path_to_add':'countries'
            }
        ]

        run_pipeline(
            file_path='cyber/events/collected.csv',
            yaml_path='cyber/keywords.yaml',
            model_path='cyber/models/linear-classifier/cyber_classification_model.pkl',
            threshold='CYBER_CLASSIFICATION_THRESHOLD',
            llm_classify_system_prompt=LLM_CLASSIFY_ARTICLE_SYSTEM_PROMPT,
            summarize_system_prompt=SUMMARIZE_ARTICLE_SYSTEM_PROMPT,
            labels=labels,
            threshold_cluster_all=0.7,
            threshold_recluster=0.85,
            incident_write_file_path='cyber/incidents/incidents.csv',
            incident_summarize_system_prompt=INCIDENT_SUMMARY_SYSTEM_PROMPT,
            incident_columns_list_to_list=incident_columns_list_to_list,
            incident_columns_string_to_list=incident_columns_string_to_list,
            incident_columns_added=incident_columns_added
        )

        bucket = get_bucket()

        data = get_csv_data('cyber/events/collected_translated_classified_with_content_reclassified_summarized_countries_clustered.csv',bucket)

        data = data[[
            'url',
            'source_url',
            'report_id',
            'date',
            'incident_id',
            'incident_start_date',
            'num_reports',
            'content',
            'summary',
            'cleaned_attacking_countries',
            'cleaned_targeted_countries',
        ]].rename(columns={
            'date':'report_start_date',
            'num_reports':'number_of_reports_in_incident',
            'cleaned_attacking_countries':'normalized_attacking_countries',
            'cleaned_targeted_countries':'normalized_targeted_countries',
        })

        for column in [
            'normalized_attacking_countries',
            'normalized_targeted_countries',
        ]:

            data.loc[data[column] == '[nan]',column] = '[]'
            data[column] = data[column].fillna('[]')

        data['report_start_date'] = data['report_start_date'].astype(str).str[:10]

        data = get_csv_data('cyber/incidents/incidents.csv',bucket)

        data = data[[
            'incident_id',
            'incident_start_date',
            'incident_summary',
            'number_of_reports',
            'content_with_date',
            'summaries',
            'url',
            'source_url',
            'cleaned_attacking_countries',
            'cleaned_targeted_countries',
        ]].rename(columns={
            'number_of_reports':'number_of_reports_in_incident',
            'content_with_date':'content_list',
            'summaries':'summary_list',
            'url':'url_list',
            'source_url':'source_url_list',
            'cleaned_attacking_countries':'normalized_attacking_countries',
            'cleaned_targeted_countries':'normalized_targeted_countries',
        })

        for column in [
            'normalized_attacking_countries',
            'normalized_targeted_countries',
        ]:

            data.loc[data[column] == '[nan]',column] = '[]'
            data[column] = data[column].fillna('[]')

        data['incident_summary'] = data['incident_summary'].str.split('\n').str[1:].apply(lambda x: '\n'.join(x)) #removing the date from the incident summary

    elif task_index == 1:

        from geoinsights_data.domains.military_aid_prompts import (
            LLM_CLASSIFY_ARTICLE_SYSTEM_PROMPT,
            SUMMARIZE_ARTICLE_SYSTEM_PROMPT,
            LABEL_COUNTRIES_IN_ARTICLE_SYSTEM_PROMPT,
            INCIDENT_SUMMARY_SYSTEM_PROMPT
        )

        columns_countries = {
            "providing_countries": {
                "column_type":"list",
                "reference_labels":COUNTRIES,
                "matching_type":"fuzzy",
                "threshold":0.7
            },
            "receiving_countries": {
                "column_type":"list",
                "reference_labels":COUNTRIES,
                "matching_type":"fuzzy",
                "threshold":0.7
            }
        }

        incident_columns_list_to_list = [
            'cleaned_providing_countries',
            'cleaned_receiving_countries'
        ]

        incident_columns_string_to_list = []

        incident_columns_added = []

        labels = [
            {
                'system_prompt':LABEL_COUNTRIES_IN_ARTICLE_SYSTEM_PROMPT,
                'columns':columns_countries,
                'path_to_add':'countries'
            }
        ]

        run_pipeline(
            file_path='geopolitics/military-aid/collected.csv',
            yaml_path='geopolitics/military-aid/keywords.yaml',
            model_path='geopolitics/military-aid/models/military-aid_classification_model.pkl',
            threshold='MILITARY_AID_CLASSIFICATION_THRESHOLD',
            llm_classify_system_prompt=LLM_CLASSIFY_ARTICLE_SYSTEM_PROMPT,
            summarize_system_prompt=SUMMARIZE_ARTICLE_SYSTEM_PROMPT,
            labels=labels,
            threshold_cluster_all=0.9,
            threshold_recluster=0.91,
            incident_write_file_path='geopolitics/military-aid/incidents_summarized.csv',
            incident_summarize_system_prompt=INCIDENT_SUMMARY_SYSTEM_PROMPT,
            incident_columns_list_to_list=incident_columns_list_to_list,
            incident_columns_string_to_list=incident_columns_string_to_list,
            incident_columns_added=incident_columns_added
        )

        bucket = get_bucket()

        data = get_csv_data('geopolitics/military-aid/collected_translated_classified_with_content_reclassified_summarized_countries_clustered.csv',bucket)

        data = data[[
            'url',
            'source_url',
            'report_id',
            'date',
            'incident_id',
            'incident_start_date',
            'num_reports',
            'content',
            'summary',
            'cleaned_providing_countries',
            'cleaned_receiving_countries',
        ]].rename(columns={
            'date':'report_start_date',
            'num_reports':'number_of_reports_in_incident',
            'cleaned_providing_countries':'normalized_providing_countries',
            'cleaned_receiving_countries':'normalized_receiving_countries'
        })

        for column in [
            'normalized_providing_countries',
            'normalized_receiving_countries'
        ]:

            data.loc[data[column] == '[nan]',column] = '[]'
            data[column] = data[column].fillna('[]')

        data['report_start_date'] = data['report_start_date'].astype(str).str[:10]

        data = get_csv_data('geopolitics/military-aid/incidents_summarized.csv',bucket)

        data = data[[
            'incident_id',
            'incident_start_date',
            'incident_summary',
            'number_of_reports',
            'content_with_date',
            'summaries',
            'url',
            'source_url',
            'cleaned_providing_countries',
            'cleaned_receiving_countries',
        ]].rename(columns={
            'number_of_reports':'number_of_reports_in_incident',
            'content_with_date':'content_list',
            'summaries':'summary_list',
            'url':'url_list',
            'source_url':'source_url_list',
            'cleaned_providing_countries':'normalized_providing_countries',
            'cleaned_receiving_countries':'normalized_receiving_countries'
        })

        for column in [
            'normalized_providing_countries',
            'normalized_receiving_countries'
        ]:

            data.loc[data[column] == '[nan]',column] = '[]'
            data[column] = data[column].fillna('[]')

        data['incident_summary'] = data['incident_summary'].str.split('\n').str[1:].apply(lambda x: '\n'.join(x)) #removing the date from the incident summary


    elif task_index == 2:

        from geoinsights_data.domains.military_offensive_prompts import (
            LLM_CLASSIFY_ARTICLE_SYSTEM_PROMPT,
            SUMMARIZE_ARTICLE_SYSTEM_PROMPT,
            LABEL_COUNTRIES_IN_ARTICLE_SYSTEM_PROMPT,
            INCIDENT_SUMMARY_SYSTEM_PROMPT
        )

        columns_countries = {
            "attacking_countries": {
                "column_type":"list",
                "reference_labels":COUNTRIES,
                "matching_type":"fuzzy",
                "threshold":0.7
            },
            "targeted_countries": {
                "column_type":"list",
                "reference_labels":COUNTRIES,
                "matching_type":"fuzzy",
                "threshold":0.7
            }
        }

        incident_columns_list_to_list = [
            'cleaned_attacking_countries',
            'cleaned_targeted_countries'
        ]

        incident_columns_string_to_list = []

        incident_columns_added = []

        labels = [
            {
                'system_prompt':LABEL_COUNTRIES_IN_ARTICLE_SYSTEM_PROMPT,
                'columns':columns_countries,
                'path_to_add':'countries'
            }
        ]

        run_pipeline(
            file_path='geopolitics/military-offensive/collected.csv',
            yaml_path='geopolitics/military-offensive/keywords.yaml',
            model_path='geopolitics/military-offensive/models/military_offensive_classification_model.pkl',
            threshold='MILITARY_OFFENSIVE_CLASSIFICATION_THRESHOLD',
            llm_classify_system_prompt=LLM_CLASSIFY_ARTICLE_SYSTEM_PROMPT,
            summarize_system_prompt=SUMMARIZE_ARTICLE_SYSTEM_PROMPT,
            labels=labels,
            threshold_cluster_all=0.7,
            threshold_recluster=0.85,
            incident_write_file_path='geopolitics/military-offensive/incidents_summarized.csv',
            incident_summarize_system_prompt=INCIDENT_SUMMARY_SYSTEM_PROMPT,
            incident_columns_list_to_list=incident_columns_list_to_list,
            incident_columns_string_to_list=incident_columns_string_to_list,
            incident_columns_added=incident_columns_added
        )

        bucket = get_bucket()

        data = get_csv_data('geopolitics/military-offensive/collected_translated_classified_with_content_reclassified_summarized_countries_clustered.csv',bucket)

        data = data[[
            'url',
            'source_url',
            'report_id',
            'date',
            'incident_id',
            'incident_start_date',
            'num_reports',
            'content',
            'summary',
            'cleaned_attacking_countries',
            'cleaned_targeted_countries',
        ]].rename(columns={
            'date':'report_start_date',
            'num_reports':'number_of_reports_in_incident',
            'cleaned_attacking_countries':'normalized_attacking_countries',
            'cleaned_targeted_countries':'normalized_targeted_countries'
        })

        for column in [
            'normalized_attacking_countries',
            'normalized_targeted_countries'
        ]:

            data.loc[data[column] == '[nan]',column] = '[]'
            data[column] = data[column].fillna('[]')

        data['report_start_date'] = data['report_start_date'].astype(str).str[:10]

        data = get_csv_data('geopolitics/military-offensive/incidents_summarized.csv',bucket)

        data = data[[
            'incident_id',
            'incident_start_date',
            'incident_summary',
            'number_of_reports',
            'content_with_date',
            'summaries',
            'url',
            'source_url',
            'cleaned_attacking_countries',
            'cleaned_targeted_countries'
        ]].rename(columns={
            'number_of_reports':'number_of_reports_in_incident',
            'content_with_date':'content_list',
            'summaries':'summary_list',
            'url':'url_list',
            'source_url':'source_url_list',
            'cleaned_attacking_countries':'normalized_attacking_countries',
            'cleaned_targeted_countries':'normalized_targeted_countries'
        })

        for column in [
            'normalized_attacking_countries',
            'normalized_targeted_countries'
        ]:

            data.loc[data[column] == '[nan]',column] = '[]'
            data[column] = data[column].fillna('[]')

        data['incident_summary'] = data['incident_summary'].str.split('\n').str[1:].apply(lambda x: '\n'.join(x)) #removing the date from the incident summary

    elif task_index == 3:

        from geoinsights_data.domains.sanctions_prompts import (
            LLM_CLASSIFY_ARTICLE_SYSTEM_PROMPT,
            SUMMARIZE_ARTICLE_SYSTEM_PROMPT,
            LABEL_COUNTRIES_IN_ARTICLE_SYSTEM_PROMPT,
            INCIDENT_SUMMARY_SYSTEM_PROMPT
        )

        columns_countries = {
            "imposing_country": {
                "column_type":"string",
                "reference_labels":COUNTRIES,
                "matching_type":"fuzzy",
                "threshold":0.9
            },
            "targeted_country": {
                "column_type":"string",
                "reference_labels":COUNTRIES,
                "matching_type":"fuzzy",
                "threshold":0.81
            }
        }

        incident_columns_list_to_list = [
        ]

        incident_columns_string_to_list = [
            'cleaned_imposing_country',
            'cleaned_targeted_country'
        ]

        incident_columns_added = []

        labels = [
            {
                'system_prompt':LABEL_COUNTRIES_IN_ARTICLE_SYSTEM_PROMPT,
                'columns':columns_countries,
                'path_to_add':'countries'
            }
        ]

        run_pipeline(
            file_path='geopolitics/sanctions/collected.csv',
            yaml_path='geopolitics/sanctions/keywords.yaml',
            model_path='geopolitics/sanctions/models/openai_sanction_classification_model.pkl',
            threshold='SANCTION_CLASSIFICATION_THRESHOLD',
            llm_classify_system_prompt=LLM_CLASSIFY_ARTICLE_SYSTEM_PROMPT,
            summarize_system_prompt=SUMMARIZE_ARTICLE_SYSTEM_PROMPT,
            labels=labels,
            threshold_cluster_all=0.7,
            threshold_recluster=0.85,
            incident_write_file_path='geopolitics/sanctions/incidents_summarized.csv',
            incident_summarize_system_prompt=INCIDENT_SUMMARY_SYSTEM_PROMPT,
            incident_columns_list_to_list=incident_columns_list_to_list,
            incident_columns_string_to_list=incident_columns_string_to_list,
            incident_columns_added=incident_columns_added
        )

        bucket = get_bucket()

        data = get_csv_data('geopolitics/sanctions/collected_translated_classified_with_content_reclassified_summarized_countries_clustered.csv',bucket)

        data = data[[
            'url',
            'source_url',
            'report_id',
            'date',
            'incident_id',
            'incident_start_date',
            'num_reports',
            'content',
            'summary',
            'cleaned_imposing_country',
            'cleaned_targeted_country',
        ]].rename(columns={
            'date':'report_start_date',
            'num_reports':'number_of_reports_in_incident',
            'cleaned_imposing_country':'normalized_imposing_country',
            'cleaned_targeted_country':'normalized_targeted_country'
        })

        for column in [
            'normalized_imposing_country',
            'normalized_targeted_country'
        ]:

            data.loc[data[column] == '[nan]',column] = '[]'
            data[column] = data[column].fillna('[]')

        data['report_start_date'] = data['report_start_date'].astype(str).str[:10]

        data = get_csv_data('geopolitics/sanctions/incidents_summarized.csv',bucket)

        data = data[[
            'incident_id',
            'incident_start_date',
            'incident_summary',
            'number_of_reports',
            'content_with_date',
            'summaries',
            'url',
            'source_url',
            'cleaned_imposing_country',
            'cleaned_targeted_country',
        ]].rename(columns={
            'number_of_reports':'number_of_reports_in_incident',
            'content_with_date':'content_list',
            'summaries':'summary_list',
            'url':'url_list',
            'source_url':'source_url_list',
            'cleaned_imposing_country':'normalized_imposing_countries',
            'cleaned_targeted_country':'normalized_targeted_countries'
        })

        for column in [
            'normalized_imposing_countries',
            'normalized_targeted_countries'
        ]:

            data.loc[data[column] == '[nan]',column] = '[]'
            data[column] = data[column].fillna('[]')

        data['incident_summary'] = data['incident_summary'].str.split('\n').str[1:].apply(lambda x: '\n'.join(x)) #removing the date from the incident summary

    elif task_index == 4:

        from geoinsights_data.domains.summits_prompts import (
            LLM_CLASSIFY_ARTICLE_SYSTEM_PROMPT,
            SUMMARIZE_ARTICLE_SYSTEM_PROMPT,
            LABEL_COUNTRIES_IN_ARTICLE_SYSTEM_PROMPT,
            INCIDENT_SUMMARY_SYSTEM_PROMPT
        )

        columns_countries = {
            'participating_countries':{
                'column_type':'list',
                'reference_labels':COUNTRIES,
                'matching_type':'fuzzy',
                'threshold':0.7
            }
        }

        incident_columns_list_to_list = [
            'cleaned_participating_countries'
        ]

        incident_columns_string_to_list = []

        incident_columns_added = []

        labels = [
            {
                'system_prompt':LABEL_COUNTRIES_IN_ARTICLE_SYSTEM_PROMPT,
                'columns':columns_countries,
                'path_to_add':'countries'
            }
        ]

        run_pipeline(
            file_path='geopolitics/summits/collected.csv',
            yaml_path='geopolitics/summits/keywords.yaml',
            model_path='geopolitics/summits/models/summits_classification_model.pkl',
            threshold='SUMMITS_CLASSIFICATION_THRESHOLD',
            llm_classify_system_prompt=LLM_CLASSIFY_ARTICLE_SYSTEM_PROMPT,
            summarize_system_prompt=SUMMARIZE_ARTICLE_SYSTEM_PROMPT,
            labels=labels,
            threshold_cluster_all=0.8,
            threshold_recluster=0.85,
            incident_write_file_path='geopolitics/summits/incidents_summarized.csv',
            incident_summarize_system_prompt=INCIDENT_SUMMARY_SYSTEM_PROMPT,
            incident_columns_list_to_list=incident_columns_list_to_list,
            incident_columns_string_to_list=incident_columns_string_to_list,
            incident_columns_added=incident_columns_added
        )

        bucket = get_bucket()

        data = get_csv_data('geopolitics/summits/collected_translated_classified_with_content_reclassified_summarized_countries_clustered.csv',bucket)

        data = data[[
            'url',
            'source_url',
            'report_id',
            'date',
            'incident_id',
            'incident_start_date',
            'num_reports',
            'content',
            'summary',
            'cleaned_participating_countries',
        ]].rename(columns={
            'date':'report_start_date',
            'num_reports':'number_of_reports_in_incident',
            'cleaned_participating_countries':'normalized_participating_countries',
        })

        for column in [
            'normalized_participating_countries',
        ]:

            data.loc[data[column] == '[nan]',column] = '[]'
            data[column] = data[column].fillna('[]')

        data['report_start_date'] = data['report_start_date'].astype(str).str[:10]

        data = get_csv_data('geopolitics/summits/incidents_summarized.csv',bucket)

        data = data[[
            'incident_id',
            'incident_start_date',
            'incident_summary',
            'number_of_reports',
            'content_with_date',
            'summaries',
            'url',
            'source_url',
            'cleaned_participating_countries',
        ]].rename(columns={
            'number_of_reports':'number_of_reports_in_incident',
            'content_with_date':'content_list',
            'summaries':'summary_list',
            'url':'url_list',
            'source_url':'source_url_list',
            'cleaned_participating_countries':'normalized_participating_countries',
        })

        for column in [
            'normalized_participating_countries',
        ]:

            data.loc[data[column] == '[nan]',column] = '[]'
            data[column] = data[column].fillna('[]')

        data['incident_summary'] = data['incident_summary'].str.split('\n').str[1:].apply(lambda x: '\n'.join(x)) #removing the date from the incident summary

if __name__ == "__main__":
    main()