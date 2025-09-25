"""
Purpose: Visualize the results from tests. Results files are in the format:
    ** NAME: *BBMethod-Dataset_Explainer_nruns#_(from)#-(to)#_counterfactual_results.csv **
                                 Repetition                  Single Sample Stability            Overall Stability
    - sample-number:               Number                            Number                    Explainer Settings
    - explanation-method:    Explainer Settings                 Explainer Settings             Identifier Phrase
    - repetition-number:           Number                       Identifier Phrase                     MAID
    - original-class:         bbmodel.predict(x)                      MAID              Jaccard 5 of AVG (with GT or -1)
    - explain-time:                 Time                               -1               Jaccard N of AVG (with GT or -1)
    - mean-abs-imp-diff:             -1                                -1         Avg pos-Jaccard of AVG (with GT or -1)
    - fidelity:               Euc Fidelity (if Hit)                    -1                   pearsonr(GT, AVG) or -1
    - hit:                   Hit for Sample int(Bool)                  -1                        MASE (AVG to GT)
    - jaccard-5:                     -1                       Jaccard of Set(exp[:5])         1-Jaccard of Set(exp[:5])
    - jaccar-N/2:                    -1                      Jaccard of Set(exp[:N/2])       1-Jaccard of Set(exp[:N/2])
    - jaccard-N:                     -1                       Jaccard of Set(exp[:])          1-Jaccard of Set(exp[:])
    - For each feature/order position (i):
        - jaccard-pos-(i):     Sorted(exp[(i)])            Jaccard of Set(exp[(i)+/-1])   1-Jaccard of Set(exp[(i)+/-1])
    - Explanation Length:        len(exp != 0)                         -1                              -1
"""

'''
What to Communicate
    i)    Fidelity and hit rate improves or at least does not change in comparison to regular BARBE
    ii)   Stability improves and is comparable with other approaches, even ones for performance
    iii)  How does each change individually impact results (None, +Ca, +Cb, +Ba, +Bb, +CaBa, ...)
    iv)   The difference inside a repetition is less than the difference across all examples (within vs. without)
    v)    The inverse jaccard (of across) and jaccard (of inner) both increase
    vi)   We can improve positionally and compare with others positionally, at least in consideration to outer diversity

Planned Visuals
    1) Box Plots: (or the dist / boxplot thing) 
        - x(explanation-method) hue(?original-class)    y(fidelity / hit-rate / jaccard)
        - x(clustering +C)      hue(balancing +B)       y(fidelity / hit-rate / stability / pearsonr / ... )
        
    2) Line Plot:
        - x(pos-(i))            hue(explanation-method) y(jaccard-pos-(i) / inv-jacccard-pos-(i)) 
        - x(n-features)         hue(explanation-method) y(explain-time / fidelity / stability) 
    
    3) Scatter Plot: (or Distribution Plot)
        - x(n-features)         hue(explanation-method) y(Explanation Length)
        
'''

import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def get_clustering_from_method(method_string):
    clustering_methods = ['Gaussian-Mixtures', 'Balanced-Clusters']
    for cluster in clustering_methods:
        if cluster in method_string:
            return cluster
    return 'None'


def get_balancing_from_method(method_string):
    balancing_methods = ['SMOTE', 'under-sampling']
    for balance in balancing_methods:
        if balance in method_string:
            return balance
    return 'None'


def check_numeric(x):
    try:
        float(x)
        return True
    except:
        return False

from dataset_helper import DATASET_CALL
def get_all_results(explainer=None, dataset=None, blackbox=None, settings=None,
                    overall=False, stability=False, pre=''):
    find_pattern = (f'{pre}'
                    f'{blackbox if blackbox is not None else "*"}-'
                    f'{dataset if dataset is not None else "*"}-*_'
                    f'{explainer if explainer is not None else "*"}_'
                    f'*.csv')

    df_string_list = glob.glob(f'results/{find_pattern}')
    df_list = list()
    for df_string in df_string_list:
        temp_df = pd.read_csv(df_string)
        temp_df['dataset-name'] = None
        for dataset_name in DATASET_CALL.keys():
            if dataset_name in df_string:
                temp_df['dataset-name'] = dataset_name

        df_list.append(temp_df)

    df = pd.concat(df_list, axis=0, ignore_index=True)

    if overall:
        df = df.loc[df['explanation-method'] == "Overall Explanation Diversity (GT Faithfulness and Inverse Jaccard)"].copy()
        if settings is not None:
            df = df.loc[df['sample-number'] == settings].copy()
        df['Clustering'] = df['sample-number'].apply(func=get_clustering_from_method)
        df['Balancing'] = df['sample-number'].apply(func=get_balancing_from_method)
        df['Correlation'] = df['fidelity'].apply(func=lambda x: x if not check_numeric(x) else abs(float(x)))
    else:
        if stability:
            df = df.loc[df['repetition-number'] == "stability"].copy()
        else:
            df = df.loc[(df['repetition-number'] != "stability") & (df['hit'] == 1)].copy()

        if settings is not None:
            df = df.loc[df['explanation-method'] == settings].copy()

        df['Clustering'] = df['explanation-method'].apply(func=get_clustering_from_method)
        df['Balancing'] = df['explanation-method'].apply(func=get_balancing_from_method)


    return df


def plot_box_barbe_tuning(res_df, y_value):
    res_df = res_df.loc[res_df[y_value].apply(func=check_numeric)].copy()

    #res_df.drop_duplicates(['dataset-name', 'sample-number', 'Clustering', 'Balancing'], inplace=True)

    res_df[y_value] = res_df[y_value].astype(float)
    res_df = res_df.loc[res_df[y_value] > -1]
    sns.boxplot(data=res_df, x='Clustering', hue='Balancing', y=y_value)
    #sns.violinplot(data=res_df,
    #               #cut=0,
    #               bw_adjust=0.5,
    #               inner='points',
    #               x='Clustering', hue='Balancing', y=y_value)
    #plt.ylim((-0.01, 0.15))
    plt.show()


def plot_line_barbe_tuning(res_df):

    #res_df = res_df.loc[res_df[y_value].apply(func=check_numeric)].copy()

    #res_df.drop_duplicates(['dataset-name', 'sample-number', 'Clustering', 'Balancing'], inplace=True)
    i = 1
    ext_res_df = {
        'Clustering': list(),
        'Balancing': list(),
        'Position': list(),
        'Jaccard': list()
    }
    while f'jaccard-pos-{i}' in res_df.columns:
        current_index = f'jaccard-pos-{i}'
        temp_res_df = res_df.loc[(res_df[current_index] != None) & (res_df[current_index].apply(func=check_numeric))].copy()
        temp_res_df[current_index] = temp_res_df[current_index].astype(float)
        temp_res_df = temp_res_df.loc[(temp_res_df[current_index] <= 1) & (temp_res_df[current_index] > -1)].copy()

        ext_res_df['Clustering'] += list(temp_res_df['Clustering'])
        ext_res_df['Balancing'] += list(temp_res_df['Balancing'])
        ext_res_df['Jaccard'] += list(temp_res_df[current_index].astype(float))
        ext_res_df['Position'] += list(temp_res_df['Clustering'].apply(func=lambda x: i))

        i += 1

    sns.lineplot(data=ext_res_df, x='Position', style='Clustering', hue='Balancing', y='Jaccard')
    plt.show()


if __name__ == "__main__":
    res_df = get_all_results(stability=False, overall=True, dataset=None, pre='supportImportance-')
    #print(res_df.columns)
    #print(res_df['fidelity'])
    plot_box_barbe_tuning(res_df, 'Correlation')
    #plot_line_barbe_tuning(res_df)


    #print(res_df)
