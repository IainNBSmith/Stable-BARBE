# Stable-BARBE

This repository contains code and pre-trained models for the stabilized post-hoc explanation approach BARBE+PBC.

The important directories and code in this repository are as follows:
* /barbe-package: contains current and previously packaged versions of BARBE which can be used.
* /data: contains csv files of the Kaggle hosted datasets which we use in our experiments.
* /pretrained_models: contains pretrained models (Random Forests and Neural Networks) for each of the seven datasets we use in our experiments.
* bias_extension.py: contains code that extends BARBE with class balancing and clustered training data.
* dataset_helper.py: contains code for opening and cleaning datasets for use with scikit-learn formatted ML methods.
* evaluation_metrics.py: contains an object which includes all evaluation metrics we use in our experiments.
* method_wrappers.py: contains wrappers for all comparison methods (LIME, S-LIME, LORE, and SHAP) to get them working and make them work with a consistent data and output format for experiments.
* experiments_bias.py: includes all code for running experiments on a parallel computing system if called in a format similar to the calls in sbarbe_third_categorical_experiments.sh or sbarbe_third_continuous_experiments.sh.
* pretraining_bb_crossvalidation.py: contains all code necessary to cross-validate and save neural network and random forest methods on all experiment datasets.
* requirements.txt: contains all requirements to run the code.

## Example Call to cBARBE
```
from bias_extension import BiasDetectionBARBE
from dataset_helper import get_dataset, get_training_proportion
from pretraining_bb_crossvalidation import cross_validate_save_model
counter_generator = RuleGuidedCounterfactual()
training_data, training_data_label, test_data, categorical_features, _ = get_dataset('Loan')
bbmodel = cross_validate_save_model(training_data, training_data_label, categorical_features, 'Loan',
                                    model_type='Random-Forest')
explainer_training_data = get_training_proportion(training_data, bbmodel_training_labels, categorical_features)

explainer = BiasDetectionBARBE(training_data=training_data)
explainer.explain(test_data.iloc[0], bbmodel)
counterfactuals = explainer.get_counterfactuals(test_data.iloc[0], bbmodel, 'N', 5)
```
