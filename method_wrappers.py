"""
TODO: we will need a table that has just RF then both NN and RF for the sake of fairness to EECE and EECEforNN
Purpose: This script wraps each method to give all of them the same data
 format, methods, and expected output shapes. Some of the processing is done
 in this script -- for example, when we generate counterfactuals -- while
 other handling is done by BARBE.

The methods handled in this script and how they are handled:
- LORE: input/training/explanation (by BARBE), counterfactual (by us)
    - (by BARBE) they added methods for getting the perturbed data
    - (by BARBE) they added methods for getting evaluation metrics
    - (by us) we added a method for getting counterfactuals (give it a fair shot while trying to be in distribution)
        - if x > number (is the counterfactual) then try x + std.dev/5
        - if x <= number then try x - std.dev/5
- DiCE: input/training/counterfactual (by us)
    - (by us) we put the training/data formatting into a class call
    - (by us) we added dummy methods and named methods for common calls
- EECE: input/training/model/counterfactual (by us)
    - (by us) we added a function to train an RF in the same way as BARBE

Known modifications (if any) done by this and other scripts that could
 impact the results:
- LORE: - Apply the counterfactual rules by adding or subtracting 1/5 of a standard deviation (if on an edge) or
        - We set the value to the middle of a rule if there is a bound
        - When not numeric we set the counterfactual to the next most likely categorical value
- DiCE: misc: Given {0, 1} class label for experiment setting
- EECE: - If the bbmodel is not a Random Forest then we train a surrogate RF the same way that original BARBE is trained
        - Added processing steps that allow for the handling of a pipelined random forest

"""
from barbe.utils.lore_interface import LoreExplainer
from barbe.perturber import BarbePerturber
import numpy as np


class WrappedLore(LoreExplainer):
    __doc__ = '''
    Reason: 
    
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


class WrappedLime:
    pass


class WrappedSLime:
    pass


class WrappedGradient:
    pass
