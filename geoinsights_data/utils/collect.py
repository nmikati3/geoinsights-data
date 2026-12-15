import pandas as pd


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

