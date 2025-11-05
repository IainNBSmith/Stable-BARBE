"""
Purpose: Visualize the results from tests. Results files are in the format:
    ** NAME: *BBMethod-Dataset_Explainer_nruns#_(from)#-(to)#_counterfactual_results.csv **
    - sample-number:                   Number
    - explanation-method:              Method (e.g. BARBE, LORE, ...)
    - counter-method:                  Settings (for BARBE)
    - restricted-flag:                 restricted or unrestricted (if un-allowed change list was passed to counterfactuals)
    - original-class:                  bbmodel.predict(x)
    - explain-time:                    BARBE time to explain x
    - fidelity:                        Euc Fidelity (BARBE)
    - hit:                             int(exp.predict(x) == bbmodel.predict(x))
    - counter-time:                    cBARBE time to find up to 5 counterfactuals
    - cpp-diversity-continuous:        DiCE training metric for difference between continuous features of counterfactual
    - diversity-continous (oops typo): DiCE eval metric for difference between continuous features of counterfactual
    - cpp-diversity-categorical:       " ^ " + categorical
    - diversity-categorical:           " ^ " + categorical
    - cpp-diversity-our-metric:        " ^ " + our distance metric
    - diversity-our-metric:            " ^ " + our distance metric
    - For each of (i) 1 to 5 counterfactuals
        - density-ratio-c-(i)          log(pdf(x)/pdf(xc(i))) -> inf means xc is a very unlikely point
        - scaled-distance-c-(i)        sum(dist(x, xc(i))/std(Xtrain))
        - counter-hit-c-(i)            int(bbmodel.predict(xc(i)) != bbmodel.predict(x))
        - continuous-proximity-c-(i)   dice_cont_distance(x, xc(i))
        - categorical-proximity-c-(i)  dice_cat_distance(x, xc(i))
"""


'''
What to Communicate
    i)    We chose the best of our options that we could
    ii)   We improved the performance of BARBE (more counterfactuals, no lowered fidelity, reasonable time)
    iii)  Our method is better or has similar performance to competitors
    iv)   Our method has very low distance from the original sample
    v)    Our method makes counterfactuals that are relatively different from eachother
    vi)   Our method gives better counterfactuals first then gets worse later
    vii)  Our method deals well with restrictions

Planned Visuals
    1) Box Plots: 
        - x(explanation-method)        hue(restricted-flag / original-class / dataset) y(diversity)
        -         ^                    hue(counterfactual-number (i))                  y(distance / ratio / proximity / counter-hit)
        -         ^                    hue()                                           y(fidelity / hit / counter-time / explain-time)
    
    2) Distribution Plots: (or scatter plots)
        - x(distance)                  hue(explanation-method)                         y(ratio)
        - x(continuous-proximity)      hue(explanation-method)                         y(categorical-proximity)              
        
    3) Line Plots: (can include error / can split along datasets / can split along classes)
        - x(counterfactual-number (i)) hue(explanation-method)                         y(distance / ratio / proximity / counter-hit)

'''


import glob
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def get_balancing_from_method(method_string):
    clustering_methods = ['under-sampling', 'SMOTE', 'none']
    for cluster in clustering_methods:
        if cluster in method_string:
            return cluster
    return 'None'


def get_clustering_from_method(method_string):
    balancing_methods = ['Gaussian-Mixtures', 'Balanced-Clusters']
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
                    overall=False, stability=False,
                    pre='signScaled-supportImportance-', result_type='stability'):
    find_pattern = (f'{pre}'
                    f'{blackbox if blackbox is not None else "*"}-'
                    f'{dataset if dataset is not None else "*"}-settingShuffle*_'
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

        if result_type == 'stability':
            temp_df = temp_df.loc[temp_df['repetition-number'] == 'stability']
        elif result_type == 'overall':
            exp = temp_df['explanation-method'].values[0]
            temp_df = temp_df.loc[temp_df['explanation-method'] == 'Overall Explanation Diversity (GT Faithfulness and Inverse Jaccard)']
            temp_df['explanation-method'] = exp
        else:
            temp_df = temp_df.loc[(temp_df['repetition-number'] != 'stability') &
                                  (temp_df['explanation-method'] != 'Overall Explanation Diversity (GT Faithfulness and Inverse Jaccard)')]

        df_list.append(temp_df)

    df = pd.concat(df_list, axis=0, ignore_index=True)

    df['Balancing'] = df['explanation-method'].apply(func=get_balancing_from_method)
    df['Clustering'] = df['explanation-method'].apply(func=get_clustering_from_method)

    use_data = True
    samples = df['dataset-name'] + "-" + df['sample-number']
    balancing_clustering = df['Balancing'] + "-" + df['Clustering']
    unique_bc = np.unique(balancing_clustering)
    for choice in unique_bc:
        in_choice = samples[balancing_clustering == choice]
        use_data = use_data & balancing_clustering.apply(func=lambda x: x in list(in_choice))

    return df.loc[use_data]


def plot_box_barbe_tuning(res_df, y_value, method=sns.boxplot):
    res_df = res_df.loc[res_df[y_value].apply(func=check_numeric)].copy()

    #res_df.drop_duplicates(['dataset-name', 'sample-number', 'Clustering', 'Balancing'], inplace=True)

    res_df[y_value] = res_df[y_value].astype(float)
    res_df = res_df.loc[res_df[y_value] != -1]
    #g = sns.FacetGrid(res_df, col='End Condition', row='Importance Selection')
    #g.map(method, 'Rule Selection', y_value, 'Tune Timing')
    g = sns.boxplot(data=res_df,
                    x='Balancing', y=y_value, hue='Clustering')
    if 'time' in y_value:
        g.set(ylim=(0, 100))
    #sns.violinplot(data=res_df,
    #               #cut=0,
    #               bw_adjust=0.5,
    #               inner='points',
    #               x='Clustering', hue='Balancing', y=y_value)
    #plt.ylim((-0.01, 0.15))
    plt.show()


def plot_line_barbe_tuning(res_df, metric):

    #res_df = res_df.loc[res_df[y_value].apply(func=check_numeric)].copy()

    #res_df.drop_duplicates(['dataset-name', 'sample-number', 'Clustering', 'Balancing'], inplace=True)
    i = 1
    ext_res_df = {
        'Rule Selection': list(),
        'End Condition': list(),
        'Tune Timing': list(),
        'Importance Selection': list(),
        'Counterfactual Number': list(),
        'Metric': list()
    }
    while f'{metric}-{i}' in res_df.columns:
        current_index = f'{metric}-{i}'
        temp_res_df = res_df.copy()
        temp_res_df[current_index] = temp_res_df[current_index].apply(func=lambda x: x if not np.isinf(x) else 100)
        temp_res_df = temp_res_df.loc[(temp_res_df[current_index] != None) & (temp_res_df[current_index].apply(func=check_numeric))].copy()
        temp_res_df[current_index] = temp_res_df[current_index].astype(float)
        if 'hit' in metric:
            temp_res_df = temp_res_df.loc[(temp_res_df[current_index] <= 1)].copy()
            temp_res_df[current_index] = temp_res_df[current_index].apply(func=lambda x: x if x != -1 else 0)
        else:
            temp_res_df = temp_res_df.loc[(temp_res_df[current_index] != -1)].copy()

        ext_res_df['Rule Selection'] += list(temp_res_df['Rule Selection'])
        ext_res_df['End Condition'] += list(temp_res_df['End Condition'])
        ext_res_df['Tune Timing'] += list(temp_res_df['Tune Timing'])
        ext_res_df['Importance Selection'] += list(temp_res_df['Importance Selection'])

        ext_res_df['Metric'] += list(temp_res_df[current_index].astype(float))
        ext_res_df['Counterfactual Number'] += list(temp_res_df['Rule Selection'].apply(func=lambda x: i))

        i += 1

    print(ext_res_df)
    #ext_res_df = pd.DataFrame.from_dict(ext_res_df)

    #g = sns.FacetGrid(data=ext_res_df, col='End Condition', row='Importance Selection')
    #g.map(sns.lineplot, 'Counterfactual Number', 'Metric', 'Tune Timing', 'Rule Selection')
    sns.relplot(data=ext_res_df, x='Counterfactual Number', y='Metric', hue='Tune Timing', style='Rule Selection',
                col='End Condition', row='Importance Selection',
                kind='line')
    plt.show()


# TODO: add lines for positional jaccard values

if __name__ == "__main__":
    res_df = get_all_results(dataset=None, explainer='BARBE', result_type='')
    #print(res_df.columns)
    #print(res_df['fidelity'])
    #res_df = res_df.loc[res_df['restricted-flag'] == 'unrestricted'].copy()
    #res_df['fidelity'] = res_df['fidelity'].apply(lambda x: x if not check_numeric(x) else abs(float(x)))
    plot_box_barbe_tuning(res_df, 'fidelity')  # scaled-distance-c, density-ratio-c
    #plot_line_barbe_tuning(res_df, 'categorical-proximity-c')
    # TODO: write experiments for others then compare things

    #print(res_df)
