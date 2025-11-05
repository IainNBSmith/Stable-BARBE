'''
This script gets settings used for each method. It also gets some particular settings for BARBE.

'''
import itertools

EXPLAINER_SETTINGS = {
    'BARBE': [{'n_perturbations': 1000,
               'learn_negation_rules': False,
               'n_bins': 5}],
    'LORE': [{}],
    'LIME': [{}],
    'S-LIME': [{}],
    'SHAP': [{}],
    'SmoothGrad': [{}]
}

EXPLAINER_NAMES = {
    'BARBE': [''],
    'LORE': ['LORE'],
    'LIME': ['LIME'],
    'S-LIME': ['S-LIME'],
    'SHAP': ['SHAP'],
    'SmoothGrad': ['SmoothGrad']
}


def get_explainer_settings(explainer):
    if 'BARBE' in explainer:
        explainer_settings = []
        explainer_names = []
        balancing_types = ['under-sampling',
                           'None',
                           'SMOTE',

                           ]
        clustering_types = ['prop-MixT',
                            'Balanced-Clusters',
                            'Gaussian-Mixtures',
                            'None'
                            ]
        all_condition_groups = itertools.product(balancing_types, clustering_types)
        criterion_seen = list()
        for balancing_method, clustering_method in all_condition_groups:
            current_settings = {'balancing_approach': balancing_method,
                                'clustering_algorithm': clustering_method,
                                'n_perturbations': 1000,
                                'learn_negation_rules': False,
                                'balance_classes': False,
                                'n_bins': 5
                                }
            explainer_settings.append(current_settings)
            explainer_names.append(f'bm-{balancing_method}_'
                                   f'cm-{clustering_method}_'
                                   f'np-{1000}_'
                                   f'nb-{5}')
            return explainer_settings, explainer_names

    else:
        explainer_settings = EXPLAINER_SETTINGS[explainer]
        explainer_names = EXPLAINER_NAMES[explainer]

    return explainer_settings, explainer_names
