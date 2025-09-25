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
from barbe.utils.lore_interface import LoreExplainer
from barbe.perturber import BarbePerturber
import numpy as np
from barbe.utils.evaluation_measures import *
from sklearn.metrics import accuracy_score
from barbe.utils.bbmodel_interface import BlackBoxWrapper
from barbe.utils.lime_interface import LimeNewPert#, SLimeNewPert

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

    def __init__(self, training_data=None, **kwargs):
        super().__init__(training_data)
        self._training_data = training_data

    def explain(self, pert_row, bbmodel, ignore_errors=None, **kwargs):
        '''
        input_data=iris_test,
                                      input_index=i,
                                      df=iris_wb_training,
                                      df_labels=list(bbmodel.predict(iris_training)),
                                      blackbox=bbmodel,
                                      discrete_use_probabilities=True
        '''
        return super().explain(input_data=pert_row,
                               input_index=pert_row.index[0],
                               df=self._training_data,
                               df_labels=list(bbmodel.predict(self._training_data)),
                               black_box=bbmodel,
                               discrete_use_probabilities=True,
                               **kwargs)


# Mostly just call the existing BARBE methods
class WrappedLime(LimeNewPert):
    def __init__(self, training_data=None, **kwargs):
        self._training_data = training_data
        self._feature_names = list(training_data.columns)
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


class WrappedSLime:
    def __init__(self):
        pass

    def explain(self, pert_row, bbmodel, ignore_errors=None, **kwargs):
        pass


# this will require a call which creates a wrapped blackbox in the format SmoothGrad expects
class WrappedSmoothGrad:
    def __init__(self):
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


# will have to pass each piece of the models, the transformer ['pre'] and the actual model ['clf']
#  I think that SHAP can handle the
class WrappedSHAP:
    def __init__(self):
        pass

    def explain(self, pert_row, bbmodel, ignore_errors=None, **kwargs):
        pass

    def predict(self, X):
        return None

    def get_surrogate_fidelity(self, **kwargs):
        return -1
