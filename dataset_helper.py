'''
This script gets and opens relative datasets.

'''
import numpy as np
# TODO: UCI Diagnostic Breast Cancer, UCI Wine, UCI Spam, UCI German Credit,
#  IBM Employee Attrition, Kaggle Loan, COMPAS

# TODO: format each file into: train, test, discrete features, ...

import pandas as pd
from ucimlrepo import fetch_ucirepo


def check_non_numeric(value):
    if pd.isna(value):
        return False
    try:
        float(value)
    except:
        return True
    return False


def get_categorical_features(dataframe, discrete_threshold=10):
    categorical_columns = list()
    numeric_finite_columns = list()
    for col_name in dataframe.columns:
        unique_values = np.unique(dataframe[col_name][~pd.isna(dataframe[col_name])])
        non_numeric_check = any([check_non_numeric(value) for value in unique_values])
        if len(unique_values) <= discrete_threshold or non_numeric_check:
            categorical_columns.append(col_name)
            if non_numeric_check:
                dataframe[col_name] = dataframe[col_name].apply(func=lambda x: x if not pd.isna(x) else 'unknown').astype(str)
            else:
                numeric_finite_columns.append(col_name)
                dataframe[col_name] = dataframe[col_name].apply(func=lambda x: x if not pd.isna(x) else -1)
        else:
            dataframe[col_name] = dataframe[col_name].apply(func=lambda x: x if not pd.isna(x) else -1).astype(float)

    return dataframe, categorical_columns, numeric_finite_columns


def get_link_data(location='', target_name='target', trim_columns=None):
    dataframe = pd.read_csv(location)
    labels = dataframe[target_name]
    dataframe.drop(target_name, axis=1, inplace=True)
    if trim_columns is not None:
        dataframe.drop(trim_columns, axis=1, inplace=True)
    return dataframe, labels


COMMON_UCI_TRIMS = ['index']


def get_uci_to_df(id_num=0, trim_columns=None):
    dataset = fetch_ucirepo(id=id_num)
    dataframe = dataset.data.features
    labels = dataset.data.targets
    dataframe.drop(COMMON_UCI_TRIMS, axis=1, inplace=True, errors='ignore')
    if trim_columns is not None:
        dataframe.drop(trim_columns, axis=1, inplace=True)
    return dataframe, labels


# Confirmed that all datasets can be opened and formatted without breaking
DATASET_CALL = {
    'Breast-Cancer': [get_uci_to_df, {'id_num': 17},
                      # Assume the role of checking the prediction assume area and radius were correct. What else being
                      #  different could cause a misclassification?
                      ['radius1', 'area1', 'radius2', 'area2', 'radius3', 'area3']],
    'Wine': [get_uci_to_df, {'id_num': 109},
             # How do we sneak into a different region without changing the visual aspects of the wine?
             ['Color_intensity', 'Hue']],
    'Spam': [get_uci_to_df, {'id_num': 94},
             # Assume the role of a scammer. How do we not get labeled as spam while keeping all the keywords we need
             #  to get clicks?
             ['word_freq_free', 'word_freq_credit', 'word_freq_money', 'word_freq_$', 'word_freq_business']],
    'German-Credit': [get_uci_to_df, {'id_num': 144},
                      # Do not change some basic aspects of the loan.
                      ['Attribute4',   # purpose
                       'Attribute7',   # present employment since
                       'Attribute9',   # personal status and sex
                       'Attribute10',  # other deptors and guarantors
                       'Attribute13',  # Age
                       'Attribute17',  # Job
                       'Attribute20'   # foreign worker flag
                       ]],
    'Employee-Attrition': [get_link_data, {'location': './data/ibm_attrition.csv',
                                           'target_name': 'Attrition',
                                           'trim_columns': ['EmployeeCount', 'EmployeeNumber', 'Over18',
                                                            'StandardHours']},
                           # Do not change everything or unchangeable things to stay employed.
                           ['Age', 'EducationField', 'Gender', 'MaritalStatus']],
    'Loan': [get_link_data, {'location': './data/loan.csv',
                             'target_name': 'Loan_Status',
                             'trim_columns': ['Loan_ID']},
             # Do not change basic things about yourself to be a lower risk.
             ['Gender', 'Married', 'Education']],
    'COMPAS': [get_link_data, {'location': 'https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv',
                               'target_name': 'two_year_recid',
                               'trim_columns': ['id', 'name', 'first', 'last', 'compas_screening_date', 'dob',
                                                'c_case_number', 'c_offense_date', 'c_arrest_date', 'r_case_number',
                                                'vr_case_number', 'screening_date', 'c_jail_in', 'c_jail_out',
                                                'r_jail_in', 'r_jail_out', 'in_custody', 'out_custody',
                                                'c_charge_desc', 'r_charge_desc', 'vr_charge_desc', 'v_screening_date', 'vr_offense_date', 'r_offense_date']},  # need to add the new removals to work online
               # Impossible to change attributes cannot change. Lack of counterfactuals could mean bias.
               ['sex', 'age', 'age_cat', 'race']]
}


def get_split_data(dataframe, labels):
    dataframe['target'] = labels
    training_data = dataframe.sample(frac=0.8, random_state=32)
    training_data_labels = training_data['target']
    training_data.drop('target', axis=1, inplace=True)
    dataframe.drop('target', axis=1, inplace=True)
    # training_data, training_data_label, test_data
    return training_data, training_data_labels, dataframe.drop(training_data.index, inplace=False, axis=0).reset_index()


def get_dataset_attribute_table(dataframe, labels, categorical_features, numeric_finite_columns,
                                restricted_features):
    number_of_samples = dataframe.shape[0]
    number_of_features = dataframe.shape[1]
    print(f'N-Samples: {number_of_samples} | N-Features: {number_of_features} | '
          f'N-Labels: {len(np.unique(labels))} | '
          f'N-Categorical: {len(categorical_features) - len(numeric_finite_columns)} | '
          f'N-Finite-Numeric: {len(numeric_finite_columns)} | '
          f'N-Restricted-Features: {len(restricted_features)}')


def get_training_proportion(training_data, bbmodel_labels, categorical_features, proportion=1, random_state=32):
    # make sure there is at least one sample of each class
    training_data['target'] = bbmodel_labels
    categorical_features += ['target']

    explainer_training_data = training_data.sample(frac=proportion, random_state=random_state)
    remaining_training_data = training_data.drop(explainer_training_data.index, axis=0, inplace=False)
    for col_name in categorical_features:
        distinct_values_in_exp = np.unique(explainer_training_data[col_name])
        all_distinct_values = np.unique(training_data[col_name])
        for unshared_value in set(all_distinct_values).difference(set(distinct_values_in_exp)):
            proportion_of_all_data = (sum(training_data[col_name] == unshared_value)*proportion + 1)//1
            if proportion_of_all_data < 1:
                proportion_of_all_data = 1
            add_data = remaining_training_data.loc[remaining_training_data[col_name] == unshared_value].sample(n=int(proportion_of_all_data), random_state=random_state)
            explainer_training_data = pd.concat([explainer_training_data, add_data], axis=0, ignore_index=True)
            remaining_training_data.drop(add_data.index, axis=0, inplace=True)

    explainer_training_data.drop('target', axis=1, inplace=True)
    training_data.drop('target', axis=1, inplace=True)
    return explainer_training_data


def get_dataset(dataset_name):
    # get data (use training the black-box then a separate unseen training for the explainer)
    dataframe, labels = DATASET_CALL[dataset_name][0](**DATASET_CALL[dataset_name][1])
    dataframe, categorical_features, numeric_finite_columns = get_categorical_features(dataframe)
    training_data, training_data_label, test_data = get_split_data(dataframe, labels)
    test_data.drop('index', axis=1, inplace=True)
    get_dataset_attribute_table(dataframe, labels, categorical_features, numeric_finite_columns,
                                DATASET_CALL[dataset_name][2])
    return training_data, training_data_label, test_data, categorical_features, DATASET_CALL[dataset_name][2]
    # training_data, training_data_label, test_data, categorical_features, restricted_features
