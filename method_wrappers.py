"""
TODO: DONES
    - LIME is now running and can be put online
    - STILL NEED: SLIME (1), LORE (2), SmoothGrad (3)

TODO: we will need a table that has just RF then both NN and RF for the sake of fairness to EECE and EECEforNN
Purpose: This script wraps each method to give all of them the same data
 format, methods, and expected output shapes. Some of the processing is done
 in this script -- for example, when we generate counterfactuals -- while
 other handling is done by BARBE.

Our comparisons include:
    - LORE: Rule based method with different perturbation strategy
    - LIME: Popular method baseline
    - S-LIME: Improvement to LIME specifically for stability
    - SmoothGrad: Gradient based explanation method (usually for images but we will include)
    - SHAP: Non-surrogate / Non-perturbation based explainer for comparison

"""
import pandas as pd
from barbe.utils.lore_interface import LoreExplainer
from barbe.perturber import BarbePerturber
import numpy as np
from barbe.utils.evaluation_measures import *
from sklearn.metrics import accuracy_score
from barbe.utils.bbmodel_interface import BlackBoxWrapper
from barbe.utils.lime_interface import LimeNewPert, SLimeNewPert
import sklearn.base
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
import shap

# TODO: Methods to add -- for each wrapper
#   1) explain(pert_row.copy(), bbmodel, ignore_errors=True)
#           -> [(feat1, imp1), (feat2, imp2), ...] where sum(imp1, imp2, ...) = 1 or None
#   2) get_surrogate_fidelity(comparison_model=bbmodel,
#                             comparison_data=test_without_perturb,
#                             weights='euclidean',
#                             original_data=pert_row)
#           -> float() or -1 if Not Applicable
#   3) predict(X) -> label (in same format as bbmodel.predict())
#   4) __init__(training_data=random_training_data,
#               **selected_exp_settings)
#           -> None (store the training data if needed later, likewise with settings)


class WrappedLore(LoreExplainer):
    __doc__ = '''
    Reason: Lore wrapper to make it output expected formats --
    
    '''

    def __init__(self, training_data=None, categorical_features=None, **kwargs):
        if categorical_features is None:
            categorical_features = list()
        self._training_data = training_data.copy()
        # get stats from the training data for counterfactuals
        self._scales = dict()
        for col_name in training_data.columns:
            is_numeric = col_name not in categorical_features
            if is_numeric:
                self._scales[col_name] = float(np.nanstd(training_data[col_name]))
                if self._scales[col_name] <= 0:
                    self._scales[col_name] = 1
            else:
                self._scales[col_name] = [list(), list()]
                for unique_value in np.unique(training_data[col_name]):
                    self._scales[col_name][0].append(unique_value)
                    self._scales[col_name][1].append(
                        sum(training_data[col_name] == unique_value) / training_data.shape[0])

                sorted_indeces = np.argsort(self._scales[col_name][1])
                self._scales[col_name][0] = np.array(self._scales[col_name][0])[sorted_indeces]
                self._scales[col_name][1] = np.array(self._scales[col_name][1])[sorted_indeces]

    def explain(self, pert_row, bbmodel, ignore_errors=None, **kwargs):
        '''
        input_data=iris_test,
                                      input_index=i,
                                      df=iris_wb_training,
                                      df_labels=list(bbmodel.predict(iris_training)),
                                      blackbox=bbmodel,
                                      discrete_use_probabilities=True
        '''
        self._training_data['target'] = list(bbmodel.predict(self._training_data.copy()))
        super().__init__(self._training_data.copy())
        pert_row_copy = pert_row.copy()
        # pert_row_copy['target'] = bbmodel.predict(pert_row_copy)
        pert_row_data = pd.concat([pert_row_copy, self._training_data.drop('target', axis=1, inplace=False)],
                                  axis=0, ignore_index=True)
        # print("Pert Data: ", pert_row_data)
        # print(pert_row_copy)
        # print(list(pert_row_data.index))
        # print(pert_row_data.index[0])
        # assert False
        explanation = super(WrappedLore, self).explain(input_data=pert_row_data,
                                                          input_index=pert_row_data.index[0],
                                                          df=self._training_data,
                                                          df_labels=list(bbmodel.predict(self._training_data)),
                                                          blackbox=bbmodel,
                                                          discrete_use_probabilities=True,
                                                          **kwargs)
        #print("EXP: ", explanation[0][0])
        if explanation is not None:
            explanation = [(key, 1) for key in explanation[0][0][1].keys()]
            explanation = sorted(explanation, key=lambda x: x[0].lower())
            #print("EXP: ", explanation)
            #assert False
        return explanation
        # TODO: convert the rule into something like a feature importance based on order / count...
        # TODO: after this we only need to get S-LIME working then run everything starting tomorrow...


# Mostly just call the existing BARBE methods
class WrappedLime(LimeNewPert):
    def __init__(self, training_data=None, **kwargs):
        self._training_data = training_data.copy()
        self._training_data.reset_index(drop=True, inplace=True)
        self._feature_names = list(training_data.columns)
        if 'target' in self._feature_names:
            self._feature_names.remove('target')
        self._init_args = kwargs
        self._n_labels = list()

    def explain(self, pert_row, bbmodel, ignore_errors=None, **kwargs):
        training_labels = bbmodel.predict(self._training_data)
        self._n_labels = len(np.unique(training_labels))
        #print(self.encoder.transform(pert_row))
        #assert False
        super().__init__(training_data=self._training_data,
                         training_labels=training_labels,
                         feature_names=self._feature_names,
                         discretizer='decile',
                         discretize_continuous=False,
                         sample_around_instance=True,
                         **self._init_args)
        explanation = self.explain_instance(data_row=pert_row,
                                            predict_fn=bbmodel.predict_proba,#(np.eye(self._n_labels, self._n_labels)[np.argmax(bbmodel.predict_proba(x))]),
                                            labels=[i for i in range(self._n_labels)],
                                            num_features=len(self._feature_names),
                                            num_samples=1000,
                                            barbe_mode=False,  # do not use barbe perturbations
                                            barbe_pert_model='standard-normal',
                                            barbe_dev_scaling=1)

        list_exp = explanation.as_list(label=0)
        formatted_explanation = {}
        total_importance = 0
        for feat, val in list_exp:
            if "=" in feat:
                new_feature = feat.split("=")[0]
                if new_feature not in formatted_explanation.keys():
                    formatted_explanation[new_feature] = 0
                formatted_explanation[new_feature] += val
            else:
                formatted_explanation[feat] = val
            total_importance += val
        return sorted([(feat, imp/total_importance) for feat, imp in formatted_explanation.items()],
                      key=lambda x: abs(x[1]), reverse=True)


class WrappedSLime(SLimeNewPert):
    def __init__(self, training_data=None, **kwargs):
        self._training_data = training_data.copy()
        self._training_data.reset_index(drop=True, inplace=True)
        self._feature_names = list(training_data.columns)
        if 'target' in self._feature_names:
            self._feature_names.remove('target')
        self._init_args = kwargs
        self._n_labels = list()

    def explain(self, pert_row, bbmodel, ignore_errors=None, **kwargs):
        training_labels = bbmodel.predict(self._training_data)
        self._n_labels = len(np.unique(training_labels))
        # print(self.encoder.transform(pert_row))
        # assert False
        #print(self._training_data)
        super().__init__(training_data=self._training_data,
                         training_labels=training_labels,
                         feature_names=self._feature_names,
                         discretizer='decile',
                         feature_selection='lasso_path',
                         discretize_continuous=False,
                         sample_around_instance=True,
                         **self._init_args)
        explanation = self.slime(data_row=pert_row,
                                 predict_fn=bbmodel.predict_proba,
                                            # (np.eye(self._n_labels, self._n_labels)[np.argmax(bbmodel.predict_proba(x))]),
                                 labels=[i for i in range(self._n_labels)],
                                 num_features=len(self._feature_names),
                                 num_samples=1000,
                                 n_max=10000,
                                 tol=1e-3)

        list_exp = explanation.as_list(label=0)
        formatted_explanation = {}
        total_importance = 0
        for feat, val in list_exp:
            if "=" in feat:
                new_feature = feat.split("=")[0]
                if new_feature not in formatted_explanation.keys():
                    formatted_explanation[new_feature] = 0
                formatted_explanation[new_feature] += val
            else:
                formatted_explanation[feat] = val
            total_importance += val
        return sorted([(feat, imp / total_importance) for feat, imp in formatted_explanation.items()],
                      key=lambda x: abs(x[1]), reverse=True)


# this will require a call which creates a wrapped blackbox in the format SmoothGrad expects
class WrappedSmoothGrad:
    def __init__(self, training_data=None, **kwargs):
        pass

    def explain(self, pert_row, bbmodel, ignore_errors=None, **kwargs):
        pass

    def predict(self, X):
        pass

    def get_surrogate_fidelity(self, comparison_model=None, comparison_data=None,
                               comparison_method=accuracy_score, weights=None, original_data=None):
        wrapped_comparison = BlackBoxWrapper(comparison_model)
        if self.encoder is not None:
            discretize_call = self.encoder.transform
        else:
            discretize_call = lambda x: x
        if weights is not None and weights in 'euclidean':
            if comparison_data is None:
                weights = euclidean_weights(discretize_call(original_data),
                                            discretize_call(self.perturbed_data))
            else:
                weights = euclidean_weights(discretize_call(original_data),
                                            discretize_call(comparison_data).to_numpy())
        elif weights is not None and weights in 'nearest-neighbors':
            if comparison_data is None:
                weights = nearest_neighbor_weights(discretize_call(original_data),
                                                   discretize_call(self.perturbed_data))
            else:
                weights = nearest_neighbor_weights(discretize_call(original_data),
                                                   discretize_call(comparison_data).to_numpy())
        # IAIN check if comparison model, data, and method is f(a,b) is comparing vectors
        # IAIN compare the surrogate to the original input model
        # IAIN set default and some alternative options for comparison of classifications
        # IAIN set default and some alternative options for comparison of classifications
        # IAIN comparison_method(y_true, y_pred)
        if (comparison_model is None) and (comparison_data is None):
            return comparison_method(wrapped_comparison.predict(self.perturbed_data),
                                     self.predict(self.perturbed_data),
                                     sample_weight=weights)
        # elif (comparison_model is None) and (comparison_data is not None):
        #    return comparison_method(self._blackbox_classification['perturbed'],
        #                             self._surrogate_classification['perturbed'],
        #                             sample_weight=weights)

        elif (comparison_model is not None) and (comparison_data is None):
            return comparison_method(wrapped_comparison.predict(self.perturbed_data),
                                     self.predict(self.perturbed_data),
                                     sample_weight=weights)
        elif (comparison_model is not None) and (comparison_data is not None):
            return comparison_method(wrapped_comparison.predict(comparison_data),
                                     self.predict(comparison_data),
                                     sample_weight=weights)


from collections import defaultdict
# will have to pass each piece of the models, the transformer ['pre'] and the actual model ['clf']
#  I think that SHAP can handle the
class WrappedSHAP:
    def __init__(self, training_data, categorical_features=None, **kwargs):
        self._training_data = training_data.copy()
        #self.encoder = CategoricalEncoder(ordinal_encoding=True)
        #enc_training = self.encoder.fit_transform(training_data)
        self.encoded_feature_names = list()
        self.unique_predictions = list()
        self.predicted_value = [None]
        self.categorical_features = list()
        for feat in categorical_features:
            if feat != 'target':
                #if not self._check_all_numeric(training_data[feat]):
                self.categorical_features.append(feat)

        self.categorical_features = list(self.categorical_features)

    def _check_all_numeric(self, X):
        try:
            X.astype(float)
            return True
        except:
            return False

    def explain(self, pert_row, bbmodel, ignore_errors=None, **kwargs):
        self.unique_predictions = np.unique(bbmodel.predict(self._training_data)).astype(str)
        #print("UP: ", list(self.unique_predictions))

        temp_predictions = defaultdict(int)
        curr_value = 1
        for prediction in self.unique_predictions:
            temp_predictions[prediction] = curr_value
            curr_value += 1
        self.unique_predictions = temp_predictions

        #self.unique_predictions.append('-2')
        #self.unique_predictions = np.array(self.unique_predictions)

        #print(np.unique(self._training_data['Credit_History']))
        #assert False
        original_row_prediction = bbmodel.predict(pert_row)
        original_type = type(original_row_prediction[0])

        temp_encoder = OneHotEncoder(sparse_output=False, handle_unknown='infrequent_if_exist')
        #temp_encoder = OrdinalEncoder(handle_unknown='ignore')
        data_cat_names = [None]
        def encoder_function(x, fit=False, inverse=False, single_case=False):
            if len(self.categorical_features) > 0:
                if not inverse:
                    data_cat = x[self.categorical_features]
                    data_not_cat = x.drop(self.categorical_features, inplace=False, axis=1)
                    if fit:
                        temp_encoder.fit(data_cat)
                    data_cat = temp_encoder.transform(data_cat)
                    #print("CAT VALS: ", data_cat)
                    #if not single_case:
                    data_cat = pd.DataFrame(data_cat, columns=temp_encoder.get_feature_names_out())
                    data_cat_names[0] = temp_encoder.get_feature_names_out()
                    for i in range(len(data_cat_names[0])):
                        #print("BEFORE", data_cat.loc[:, data_cat_names[0][i]])
                        #print(data_cat.loc[:, data_cat_names[0][i]].shape)
                        #print(data_not_cat.shape)
                        data_not_cat[data_cat_names[0][i]] = list(data_cat.loc[:, data_cat_names[0][i]].values)
                        #print("AFTER", data_not_cat[data_cat_names[0][i]])
                    #data_not_cat[data_cat_names[0]] = data_cat
                    return data_not_cat#pd.concat([data_not_cat, data_cat], axis=1, ignore_index=True)
                else:
                    #print("HERE: ", x[data_cat_names[0]])
                    #print("CATS: ", list(set(self._training_data.columns).difference(self.categorical_features)))
                    for cat_name in self.categorical_features:
                        matched_features = list()
                        for feat in data_cat_names[0]:
                            if cat_name in feat:
                                matched_features.append(feat)

                        x[matched_features] = list(x[matched_features].apply(func=lambda y: np.eye(len(y), len(y))[np.argmax(y.to_numpy())], axis=1))

                        #print(x[matched_features])
                    inv_cat = temp_encoder.inverse_transform(x[data_cat_names[0]])
                    x = pd.DataFrame(np.nan_to_num(x.drop(data_cat_names[0], axis=1, inplace=False)),
                                     columns=list(set(self._training_data.columns).difference(self.categorical_features)))
                    for i in range(len(self.categorical_features)):
                        cat_feat = self.categorical_features[i]
                        x[cat_feat] = list(inv_cat[:, i])
                        #print(x[cat_feat])
                    #print("HERE:", x.values[0])
                    #print("HERE:", x.values[1])
                    #print("HERE:", x.values[2])
                    #print("HERE:", x.values[3])
                    return x
                #return pd.concat([x.drop(self.categorical_features, inplace=False, axis=1), inv_cat])
            else:
                return x if not inverse else pd.DataFrame(x, columns=self._training_data.columns)

        #self.encoder = encoder_function  #sklearn.base.clone(bbmodel['pre'])
        #self.encoder.fit(self._training_data)
        #for i in range(self._training_data.values.shape[0]):
        #    if None in self._training_data.values[i]:
        #        print("HAS NONES???", self._training_data.values[i])
        new_data = encoder_function(self._training_data, fit=True)

        #print(new_data)
        #bbmodel = bbmodel['clf']

        self.encoded_feature_names = list(new_data.columns)

        def model_predict(data_array):
            data_inverse = encoder_function(pd.DataFrame(np.nan_to_num(data_array),
                                                         columns=self.encoded_feature_names),
                                            inverse=True)

            return np.array([self.unique_predictions[str(pred)] for pred in bbmodel.predict(data_inverse)])

        #print(bbmodel['clf'].predict(bbmodel['pre'].transform(self._training_data)))
        enc_training = encoder_function(self._training_data)  #.to_numpy()
        #print("INITIAL TRAINING PROBLEM?", enc_training[['Credit_History', 'ApplicantIncome']])
        explainer = shap.Explainer(model_predict, enc_training.to_numpy())

        #print(bbmodel['pre'].transform(pert_row))
        #print("ENCODED VALUES: ", encoder_function(pert_row, single_case=True).values)
        shap_values = explainer(encoder_function(pert_row, single_case=True)) #.to_numpy())
        #print(shap_values)

        #print("SHAP: ", shap_values)
        #print(self.encoded_feature_names)
        formatted_explanation = None
        if not np.all(np.isnan(shap_values[0].values)):
            sum_abs_imp = np.nansum(np.abs(shap_values[0].values))
            if sum_abs_imp != 0:
                formatted_explanation = dict()
                for feature in list(self._training_data.columns):
                    #imp = np.nansum(shap_values[0].values[np.array([(feature in enc_name) for enc_name in self.encoded_feature_names])])
                    imp = 0
                    for i in range(len(self.encoded_feature_names)):
                        enc_feature = self.encoded_feature_names[i]
                        if feature in enc_feature and not np.isnan(shap_values[0].values[i]):
                            imp += shap_values[0].values[i]
                    if not np.isnan(imp):
                        formatted_explanation[feature] = imp/sum_abs_imp

                #print(formatted_explanation)
                formatted_explanation = sorted(formatted_explanation.items(), key=lambda x: abs(x[1]), reverse=True)

            #print(original_type)
            self.predicted_value = [original_type(self.unique_predictions[int(round(shap_values[0].base_values))])]
            #print(self.predicted_value)
            #print(original_row_prediction)
            #print("FORMATTED: ", formatted_explanation)
        return formatted_explanation

    def predict(self, X):
        return self.predicted_value

    def get_surrogate_fidelity(self, **kwargs):
        return -1
