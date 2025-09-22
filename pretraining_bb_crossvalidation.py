"""
Purpose: This script gives utilities to train and save a black-box model. It also implements any required cross
 validation, ensuring that the models used are realistic.

"""
import dill
import itertools
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split

MODEL_SETTING = {
    'Random-Forest': {'n_estimators': [2, 5, 10, 20, 50],
                      'max_depth': [4, 10, 20, None],
                      'min_samples_split': [2, 10, 20, 40],
                      'min_samples_leaf': [1, 2, 10],
                      'bootstrap': [True, False]},
    'Neural-Network': {'hidden_layer_sizes': [(5, 2,), (5, 5,), (10, 5,),
                                              (10, 10,), (50, 10,), (50, 50,),
                                              (50, 10, 10,), (50, 50, 10,)],
                       'activation': ['logistic', 'tanh', 'relu'],
                       'solver': ['lbfgs', 'sgd', 'adam'],
                       'alpha': [0.00001, 0.0001, 0.001, 0.01, 0.1],
                       'early_stopping': [True, False],
                       'tol': [1e-10, 1e-5, 1e-2]}
}

MODEL_CALLS = {
    'Random-Forest': RandomForestClassifier,
    'Neural-Network': MLPClassifier
}


def cross_validate_save_model(training_data, training_data_labels, categorical_features, data_name,
                              model_type='Random-Forest'):
    final_model_name = f'{model_type}_{data_name}_cv.pickle'
    try:
        with open(f'./pretrained_models/{final_model_name}', 'rb') as file:
            bbmodel = dill.load(file)
    except:
        X_train, X_test, y_train, y_test = train_test_split(training_data, training_data_labels, test_size=0.2,
                                                            random_state=32)
        all_options = [item for key, item in MODEL_SETTING[model_type].items()]
        all_combinations = itertools.product(*all_options)
        bbmodel = None
        encoder = Pipeline([('encoder', OneHotEncoder(handle_unknown='ignore'))])
        preprocess = ColumnTransformer([('enc', encoder, categorical_features)], remainder='passthrough')
        # make each setting dict combining each option
        best_model = (0, dict())
        for setting_combination in all_combinations:
            settings_selected = dict()
            i = 0
            for key in MODEL_SETTING[model_type].keys():
                settings_selected[key] = setting_combination[i]
                i += 1
            settings_valid = True
            try:
                vmodel = Pipeline([('pre', preprocess),
                                   ('clf', MODEL_CALLS[model_type](**settings_selected))])
            except:
                settings_valid = False
            if settings_valid:
                vmodel.fit(X_train, y_train)
                temp_performance = balanced_accuracy_score(y_test, vmodel.predict(X_test))
                print(settings_selected, " -> ", temp_performance)
                if temp_performance > best_model[0]:
                    best_model = (temp_performance, settings_selected)
        # train the best settings with all of the data
        print(best_model[1], " -> ", best_model[0])
        bbmodel = Pipeline([('pre', preprocess),
                            ('clf', MODEL_CALLS[model_type](**best_model[1]))])
        bbmodel.fit(training_data, training_data_labels)
        # pickle and return the final model (name should be the f"{model_type}_{data_name}_cv.pickle")
        with open(f'./pretrained_models/{final_model_name}', 'wb') as file:
            dill.dump(bbmodel, file)
    return bbmodel
