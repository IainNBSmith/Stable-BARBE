'''
#NOTE: just added 1/3 ratio rather than 80% ratio, competitors may need to be rerun
This script contains code for each experiment we ran on BARBE, LORE, LIME, S-LIME, and 'Gradient Method'.
It establishes a basic experimental setup for each method along with a setup for
 comparing each adjustment to rule selection we ran on BARBE.

TODO: add a file "experiments_faithfulness.py" which will have (will do time permitting)
    1) OpenXAI Faithfulness evaluation (retrain explainer without the bottom k features)
        - Does performance stay the same?
        - Does the explanation stay the same?
        - When does it break if at all? (we simply state that some number of features are not perturbed)
    2) No (or limited) repetitions
        - Not super relevant
        - Just increases processing time

'''
import sys
#print(sys.path)
#assert False
import multiprocessing as mp
import os

import barbe.perturber

from evaluation_metrics import *
import dill
from itertools import product

# experiments to see which of Lime, Uniform, Standard-Normal, Multi-Normal, Clustered-Normal, t-Distribution, Chauchy
#  perform the best in terms of fidelity values

# pert_fidelity = barbe[i].fidelity() -> training accuracy
# train_fidelity = barbe[i].fidelity(training_data, bbmodel) -> single blind / validation accuracy
# test_fidelity = barbe[i].fidelity(bbmodel_data, bbmodel) -> double blind / testing accuracy

#from barbe.utils.lime_interface import LimeNewPert, VAELimeNewPert
#from barbe.utils.lore_interface import LoreExplainer
#from barbe.utils.bbmodel_interface import BlackBoxWrapper
#from barbe.utils.fieap_interface import FIEAPClassifier
#from barbe.discretizer import CategoricalEncoder
from datetime import datetime
import os
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
import random
from numpy.random import RandomState
from barbe.explainer import BARBE
from barbe.utils.evaluation_measures import EuclideanDistanceInterval
import numpy as np
import traceback
import matplotlib.pyplot as plt
from barbe.utils.simulation_datasets import *
import time

from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.compose import ColumnTransformer

from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
import pickle
from functools import partial
from evaluation_metrics import StabilityMetrics
#from stable_extension import ClusterBalancedBARBE
from bias_extension import BiasDetectionBARBE
from method_wrappers import WrappedLime, WrappedSLime, WrappedSHAP#, WrappedGradient
EXPLAINER_OBJECTS = {
    'BARBE': BiasDetectionBARBE,
    'LIME': WrappedLime,
    'S-LIME': WrappedSLime,
    'SHAP': WrappedSHAP
}


# ***************** EXPERIMENTAL SETUP ***************** #
def single_repetition(jj, explainer_call=None,
                      selected_exp_settings=None,
                      head_results_row=None,
                      pert_row=None,
                      bbmodel=None,
                      evaluation_metrics=None,
                      relative_metrics=None,
                      training_data=None,
                      test_without_perturb=None,
                      bbmodel_training_labels=None,
                      categorical_features=None,
                      distance_function=None,
                      perturbed_rows=None,
                      explainer_name=None):
    # TODO: check if we can pool resources and run parallel experiments alongside these parallel ones
    #  probably just divide up resources to make npools that each have 10 cpus from the main process...
    # input everything that is needed and also the repetition number
    # train explainer and get all other metrics
    # handle exceptions, like asking for a prediction when there is none for example
    # return explanation and results row
    counter_settings = {'rule_selection_criteria': 'surrogate-criterion',
                        'average_criteria_on_features': True,
                        'tuning': 'condition-based',
                        'end_condition': 'both',
                        'rule_reuse': 'drop-all'}
    unique_prediction = np.unique(bbmodel.predict(training_data))
    formatted_counters = None
    formatted_rules = None
    try:
        result_row = head_results_row.copy()
        result_row.append(jj + 1)  # repetition-number
        # random sample the training data again...
        # CHANGED HERE
        random_training_data = get_training_proportion(training_data, bbmodel_training_labels, categorical_features,
                                                       proportion=1/3, random_state=[32, 57, 89, 1123, 78413, 12, 765, 74111, 89, 1][jj])
        #training_data = training_data.sample(frac=0.8, random_state=[32, 57, 89, 1123, 78413,
        #                                                             12, 765, 74111, 89, 1][jj])

        # makes an explainer object from whichever named method was given
        if 'SHAP' in explainer_name:
            selected_exp_settings['categorical_features'] = categorical_features
        explainer = explainer_call(training_data=random_training_data,
                                   **selected_exp_settings)

        start = time.time()
        #print("PERTURBED ROWS")
        #print(perturbed_rows.shape)
        #print(perturbed_rows)
        explanation = explainer.explain(perturbed_rows.iloc[jj:(jj+1)].copy(), bbmodel, ignore_errors=True)
        end = time.time()
        #print("RULES: ", jj, explainer.get_rules())

        input_row = pd.DataFrame(columns=list(training_data), index=[0])
        input_row.loc[0, :] = perturbed_rows.iloc[jj:(jj+1)].to_numpy().reshape((1, -1))

        result_row.append(bbmodel.predict(input_row.copy())[0])  # original-class
        result_row.append(end - start)  # explain-time

        explanation_check = explanation is not None
        result_row.append(-1)
        if len(unique_prediction) > 1:
            wanted_class = unique_prediction[0] if bbmodel.predict(input_row)[0] == unique_prediction[1] else \
            unique_prediction[1]
        else:
            wanted_class = None

        if explanation_check:
            if False:#'BARBE' in explainer_name:
                all_counterfactuals = explainer.get_counterfactuals(perturbed_rows.iloc[jj:(jj+1)].copy(), bbmodel, wanted_class,
                                                                    n_counterfactuals=5, distance_calculator=distance_function,
                                                                    **counter_settings)
            exp_local_fidelity = explainer.get_surrogate_fidelity(comparison_model=bbmodel,
                                                                  comparison_data=test_without_perturb,
                                                                  weights='euclidean',
                                                                  original_data=perturbed_rows.iloc[jj:(jj+1)])

            result_row.append(exp_local_fidelity)  # fidelity

            extra_details = {
                "Rep-Number": int(jj+1),
                "Sample-Number": pert_row.index[0]
            }
            if False:#'BARBE' in explainer_name:
                formatted_counters = explainer.format_counterfactuals(perturbed_rows.iloc[jj:(jj+1)], all_counterfactuals,
                                                                      extra_details=extra_details)
                formatted_rules = explainer.format_rules(all_counterfactuals,
                                                         extra_details=extra_details)

            result_row.append(relative_metrics.hit_rate(pert_row, explainer))  # hit-rate
        else:
            result_row.append(-1)
            result_row.append(-1)
        if explanation is None:
            for _ in range(4+training_data.shape[1]):  # put -1 where jaccard metrics are
                result_row.append(-1)
        else:
            result_row.append(-1)
            result_row.append(-1)
            result_row.append(-1)
            result_row.append(-1)
            for i in range(training_data.shape[1]):
                if i < len(explanation):
                    result_row.append(f'{explanation[i][0]}: {explanation[i][1]}')
                else:
                    result_row.append(-1)

        for metric, metric_call in evaluation_metrics.items():
            result_row.append(metric_call(explanation))

        return explanation, result_row, formatted_counters, formatted_rules

    except Exception as e:
        print(traceback.format_exc())
        return None, str(e), None, None


def stability_experiment(training_data,  # data used to train explainer
                         training_data_label,  # labels of training data required by some methods
                         perturb_data,  # data to explain
                         test_data,  # test data for fidelity evaluation
                         bbmodel,  # pretrained black-box if needed
                         n_repetitions=10,
                         explainer_name="BARBE",
                         discrete_features=None,  # discrete features if required by explainer
                         restricted_features=None,  # features to restrict for further counterfactuals
                         explainer_settings=None,  # extra settings for the explainer
                         exp_settings_names=None,
                         counterfactual_settings=None,  # extra settings for the counterfactuals
                         counter_settings_names=None,
                         local_test_start=0,
                         local_test_end=50,
                         data_name="data"):

    explainer_call = EXPLAINER_OBJECTS[explainer_name]

    # TODO: make this set up folds to run the experiments over and then be more generic
    if restricted_features is None:
        restricted_features = []
    if explainer_settings is None:
        explainer_settings = [{}]
    if exp_settings_names is None:
        exp_settings_names = ['']
    if len(exp_settings_names) < len(explainer_settings):
        exp_settings_names += [str(i) for i in range(len(explainer_settings) - len(exp_settings_names))]

    relative_metrics = StabilityMetrics(training_data, bbmodel)  # requires training data
    data_perturber = barbe.perturber.BarbePerturber(training_data=training_data, dev_scaling_factor=10,
                                                    random_seed=8577)  # randomly chosen seed so that perturbations are consistent
    #relative_metrics.ground_truth_faithfulness([])
    #assert False
    evaluation_metrics = {'Explanation Length': relative_metrics.exp_length  # how many non-zero features are in exp
                          }
    result_column_names = ['sample-number', 'explanation-method', 'repetition-number',
                           'original-class', 'explain-time', 'mean-abs-imp-diff', 'fidelity', 'hit',
                           'jaccard-5',  # top 5 since many will look at these
                           'jaccard-N/2',  # top N/2 to accommodate size better
                           'jaccard-N',  # top N for long explanations and to cover our bases
                           'RIS'  # relative input stability
                           ]
    for i in range(training_data.shape[1]):  # consider each position since we do not know how long the ground truth is
        result_column_names.append(f'jaccard-pos-{i+1}')

    for metric in evaluation_metrics.keys():
        result_column_names.append(f'{metric}')

    results = pd.DataFrame(columns=result_column_names)

    index_begin = local_test_start
    list_average_explanation = [list() for j in range(len(explainer_settings))]  # tracks average explanation for each sample

    start_iteration = datetime.now()

    all_counters = list()
    all_rules = list()
    for i in range(local_test_start, local_test_end):

        pert_row = perturb_data.iloc[i:(i+1)]  # row to explain
        test_without_perturb = test_data.drop(i, inplace=False, axis=0)  # tests without the explained sample


        perturbed_rows = data_perturber.produce_perturbation(100*n_repetitions, data_row=pert_row.copy())
        class_labels = bbmodel.predict(perturbed_rows)
        perturbed_rows = perturbed_rows.loc[class_labels == class_labels[0]]
        perturbed_rows.reset_index(drop=True)

        #print("LABELS:")
        #print(class_labels)
        #print(perturbed_rows.shape)



        prev_time = start_iteration
        start_iteration = datetime.now()

        print(f'{data_name} | Running Sample: {i} of {local_test_end} '
              f'| Prev Start: {prev_time} | Current Start: {start_iteration}')
        print(''.join(['|' for _ in range(int(20*(i-local_test_start)/(local_test_end - local_test_start)))]),
              ''.join(['_' for _ in range(int(20*(local_test_end - i)/(local_test_end - local_test_start)))]),
              flush=True)
        for j in range(len(explainer_settings)):
            selected_exp_name, selected_exp_settings = explainer_settings[j]
            #print(f"Started Experiment {i} for settings {selected_exp_name} | "
            #      f"Start: {start_iteration} | Prev End: {prev_time}")
            result_row = list()
            result_row.append(i)  # sample-number
            result_row.append(selected_exp_name)  # explanation-method
            head_results_row = result_row.copy()

            all_repetitions = [single_repetition(jj, explainer_call=explainer_call,
                                                     selected_exp_settings=selected_exp_settings,
                                                     head_results_row=head_results_row.copy(),
                                                     pert_row=pert_row,
                                                     bbmodel=bbmodel,
                                                     evaluation_metrics=evaluation_metrics,
                                                     relative_metrics=relative_metrics,
                                                     training_data=training_data,
                                                     test_without_perturb=test_without_perturb,
                                                     bbmodel_training_labels=training_data_label,
                                                     categorical_features=discrete_features,
                                                     distance_function=relative_metrics,
                                                     perturbed_rows=perturbed_rows,
                                                     explainer_name=explainer_name
                                                 ) for jj in range(n_repetitions)]

            if all_repetitions is not None:
                all_explanations = list()
                average_explanation = dict()
                n_explanations = sum([int(importance is not None) for importance , _, _, _ in all_repetitions])
                for rep_result in all_repetitions:
                    importance, ind_result, counter_list, rules_list = rep_result
                    if counter_list is not None:
                        all_counters.append(counter_list)
                        all_rules.append(rules_list)
                    results.loc[results.shape[0]] = ind_result
                    if importance is not None:
                        temp_importance = list()
                        #print(importance)
                        for feat, imp in importance:
                            if abs(imp) > 1e-8:
                                temp_importance.append((feat, imp))
                        importance = temp_importance
                        #importance = [(feat, imp) for feat, imp in importance if abs(imp) > 1e-8]
                        #print(importance)
                        all_explanations.append(importance)
                        for key, imp in importance:
                            if key not in average_explanation.keys():
                                average_explanation[key] = 0
                            average_explanation[key] += imp/n_explanations
                    elif not isinstance(ind_result, list):
                        print(f"REPETITION ERROR {selected_exp_name}: {ind_result}")
                list_average_explanation[j].append(average_explanation)

                # calculate metrics that need every result
                head_results_row.append('stability')
                maid = relative_metrics.mean_absolute_importance_difference(all_explanations)
                head_results_row.append(maid)
                print("MAID: ", maid)
                for _ in range(4):  # put -1 where other metrics are (fidelity, hit-rate, train-time, original class)
                    head_results_row.append(-1)

                # jaccard stability metrics
                jc5 = relative_metrics.jaccard_index(all_explanations, 5)
                jcn = relative_metrics.jaccard_index(all_explanations, training_data.shape[1]//2)
                jcf = relative_metrics.jaccard_index(all_explanations, training_data.shape[1])
                print("Jaccard 5: ", jc5)
                print("Jaccard N/2: ", jcn)
                print("Jaccard N: ", jcf)
                head_results_row.append(jc5)
                head_results_row.append(jcn)
                head_results_row.append(jcf)

                ris = relative_metrics.relative_input_stability(all_explanations, 0, perturbed_rows)
                print("RIS: ", ris)
                head_results_row.append(ris)

                for k in range(training_data.shape[1]):
                    print(f"Jaccard Pos {k+1}:", relative_metrics.position_jaccard_index(all_explanations, k))
                    head_results_row.append(relative_metrics.position_jaccard_index(all_explanations, k))

                for metric, metric_call in evaluation_metrics.items():
                    head_results_row.append(-1)

                results.loc[results.shape[0]] = head_results_row

    for j in range(len(explainer_settings)):
        all_explanations = [sorted(list_average_explanation[j][i].items(), key=lambda x: x[1], reverse=True) for i in range(len(list_average_explanation[j]))]
        result_row = list()
        selected_exp_name, _ = explainer_settings[j]
        result_row.append(str(selected_exp_name))  # sample-number
        result_row.append('Overall Explanation Diversity (GT Faithfulness and Inverse Jaccard)')  # explanation-method

        # for this position replace ground_truth fidelity with
        jc5, jcg, oo, rank_correlation, explanation_average_mase = relative_metrics.ground_truth_faithfulness(all_explanations)
        print(jc5, jcg, oo, rank_correlation, explanation_average_mase)
        maid = relative_metrics.mean_absolute_importance_difference(all_explanations)
        #for _ in range(4):  # put -1 where other metrics are (same as above)
        #    result_row.append(-1)
        print(maid)
        result_row.append(maid)
        result_row.append(jc5)
        result_row.append(jcg)
        result_row.append(oo)
        result_row.append(rank_correlation)
        result_row.append(explanation_average_mase)

        jc5 = 1 - relative_metrics.jaccard_index(all_explanations, 5)
        jcn = 1 - relative_metrics.jaccard_index(all_explanations, training_data.shape[1] // 2)
        jcf = 1 - relative_metrics.jaccard_index(all_explanations, training_data.shape[1])
        print("Inv Jaccard 5: ", jc5)
        print("Inv Jaccard N/2: ", jcn)
        print("Inv Jaccard N: ", jcf)
        result_row.append(jc5)
        result_row.append(jcn)
        result_row.append(jcf)
        result_row.append(-1)

        for k in range(training_data.shape[1]):
            pos_k_jaccard = 1 - relative_metrics.position_jaccard_index(all_explanations, k)
            print(f"Inv Jaccard Pos {k+1}:", pos_k_jaccard)
            result_row.append(pos_k_jaccard)

        for metric, metric_call in evaluation_metrics.items():
            result_row.append(-1)

        results.loc[results.shape[0]] = result_row

    if results.shape[0] > 0:
        results.to_csv("results/" + "_".join([data_name,
                                              str(explainer_name),
                                              "nruns" + str(local_test_end - local_test_start)]) +
                       f"_{index_begin}-{local_test_end - 1}"
                       f"_stability_results.csv")
    if len(all_counters) > 0:
        counter_df = pd.concat(all_counters, ignore_index=True)
        rules_df = pd.concat(all_rules, ignore_index=True)
        counter_df.to_csv("results/" + "_".join([data_name,
                                              str(explainer_name),
                                              "nruns" + str(local_test_end - local_test_start)]) +
                       f"_{index_begin}-{local_test_end - 1}"
                       f"_counters.csv")
        rules_df.to_csv("results/" + "_".join([data_name,
                                              str(explainer_name),
                                              "nruns" + str(local_test_end - local_test_start)]) +
                       f"_{index_begin}-{local_test_end - 1}"
                       f"_rules.csv")


def check_results_exist(exp_combs):  # checking will still take a while
    final_experiments = list()
    for assigned_exp in exp_combs:
        blackbox, dataset, explainers_assigned, sample_splits = assigned_exp
        low_split, high_split = sample_splits
        n_shuffle, explainers_assigned = explainers_assigned
        data_name = f'thirdBiasStabilityTests-{blackbox}-{dataset}-settingShuffle{n_shuffle}'
        result_name = ("results/" + "_".join([data_name, str(explainer),
                                             "nruns" + str(high_split-low_split)]) +
                       f"_{low_split}-{high_split - 1}"
                       f"_stability_results.csv")
        if not os.path.isfile(result_name):  # may result in the final of an odd group being rerun but, whatever...
            #print("ADDED EXPERIMENT: ", result_name)
            final_experiments.append(assigned_exp)
        #else:
        #    print("ALREADY RAN: ", assigned_exp)

    return final_experiments


# ***************** INDIVIDUAL EXPERIMENTS ***************** #
import sys
from dataset_helper import get_dataset, get_training_proportion
from pretraining_bb_crossvalidation import cross_validate_save_model
from explainer_helper import get_explainer_settings
import random

# get data and black box selected in command line
# request 52 experiments each
"""
Split experiments into groups of 10 for 2 reasons.
    1) 10 is a relatively small size to get results sooner
    2) 10 items in a group means the inverse Jaccard is evaluated similarly.
"""
minimum_saved_unit_size = 10
# seconds for one run + 60 to make an average
average_granular_unit_time = (60+60)*10*3  # seconds * repetitions * number_settings_given

rethread_cpu_time = 300
_, explainer, target_items, mode = sys.argv[:4]
experiment_datasets = sys.argv[4:]

target_items = int(target_items)

# 14 combinations, 56 cpus (each task and model is split in 4 pieces for processing)
black_box_methods = ['Random-Forest', 'Neural-Network']  # 'Random-Forest',
#experiment_datasets = ['Loan']#['German-Credit']#, 'COMPAS', 'Loan', 'Employee-Attrition',
#                       #'Wine', 'Spam', 'Breast-Cancer']
explainer_settings, explainer_names = get_explainer_settings(explainer)
explainer_setting_pairs = [(explainer_names[i], explainer_settings[i]) for i in range(len(explainer_settings))]
# randomize to distribute the load
#random.Random(32).shuffle(explainer_setting_pairs)

# split into 3 pieces
if explainer == 'BARBE':
    # redid this so that each individual does not run three sets of parameters, they will instead each run one to hopefully speed up processing
    explainer_setting_pairs = [(j, [explainer_setting_pairs[j]]) for j in range(0, len(explainer_setting_pairs))]
else:
    # for each other, we will be calling each of LIME, S-LIME, and SHAP separately for 6 jobs
    explainer_setting_pairs = [(0, explainer_setting_pairs)]

perturbed_sample_splits = [(i, i+minimum_saved_unit_size if i+minimum_saved_unit_size < target_items else target_items) for i in range(0, int(target_items), minimum_saved_unit_size)]

experiment_combinations = list(product(black_box_methods, experiment_datasets, explainer_setting_pairs, perturbed_sample_splits))

# avoid rerunning some experiments if the results are already there
experiment_combinations = check_results_exist(experiment_combinations)

# shuffle the whole set of combinations for better distribution
#random.Random(32).shuffle(experiment_combinations)

ncpus = int(os.environ.get('SLURM_CPUS_PER_TASK', default=1))

expected_time_to_complete = (average_granular_unit_time + rethread_cpu_time)*len(experiment_combinations)/ncpus
print(f"Starting Experiments Expected Time to Complete: {expected_time_to_complete}")
print(f'Total Number of Experiments to Complete: ({len(experiment_combinations)})')


def worker_process_call(experiment_assigned):
    blackbox, dataset, explainers_assigned, sample_splits = experiment_assigned
    low_split, high_split = sample_splits
    n_shuffle, explainers_assigned = explainers_assigned
    #print(n_shuffle, explainers_assigned)

    training_data, training_data_label, test_data, categorical_features, restricted_features = get_dataset(dataset)

    bbmodel = cross_validate_save_model(training_data, training_data_label, categorical_features, dataset,
                                        model_type=blackbox)
    #return
    bbmodel_training_labels = bbmodel.predict(training_data)
    explainer_training_data = get_training_proportion(training_data, bbmodel_training_labels, categorical_features)
    explainer_training_data_label = bbmodel.predict(explainer_training_data)
    #return

    stability_experiment(explainer_training_data, explainer_training_data_label,
                         test_data, test_data,
                         bbmodel,
                         explainer_name=f'{explainer}',
                         discrete_features=categorical_features,
                         restricted_features=restricted_features,
                         explainer_settings=explainers_assigned,
                         local_test_start=int(low_split),
                         local_test_end=int(high_split) if high_split < test_data.shape[0] else int(test_data.shape[0]),
                         data_name=f'thirdBiasStabilityTests-{blackbox}-{dataset}-settingShuffle{n_shuffle}')


if ncpus == 1:
    for experiment in experiment_combinations:
        worker_process_call(experiment)
else:
    with mp.Pool(processes=ncpus) as pool:
        pool.map(worker_process_call, experiment_combinations)
