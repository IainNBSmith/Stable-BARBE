"""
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
class WrappedLime:
    pass


class WrappedSLime:
    pass


# this will require a call which creates a wrapped blackbox in the format SmoothGrad expects
class WrappedSmoothGrad:
    pass


# will have to pass each piece of the models, the transformer ['pre'] and the actual model ['clf']
#  I think that SHAP can handle the
class WrappedSHAP:
    pass
