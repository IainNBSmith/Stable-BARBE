'''
This script gets settings used for each method. It also gets some particular settings for BARBE.

'''
import itertools

EXPLAINER_SETTINGS = {
    'BARBE': [{'n_perturbations': 1000,
               'learn_negation_rules': False,  # TODO: try a run with the negation rules too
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
        distribution = ['standard-normal', 'normal']
        balancing_types = ['None',
                           'under-sampling',
                           'SMOTE'
                           ]
        clustering_types = ['None',
                            'KMeans',
                            # 'Gaussian-Mixtures',  # implemented but not relevant for the test comparison
                            'MixT',
                            'prop-MixT',
                            ]
        all_condition_groups = itertools.product(distribution, balancing_types, clustering_types)
        criterion_seen = list()
        for distribution, balancing_method, clustering_method in all_condition_groups:
            current_settings = {'perturbation_type': distribution,
                                'balancing_approach': balancing_method,
                                'clustering_algorithm': clustering_method,
                                'n_perturbations': 1000,
                                'learn_negation_rules': False,  # original sample, sample countered
                                'balance_classes': False,  # TODO: add experiments for multiple samples from one explanation
                                'n_bins': 5  # TODO: add metrics to the counterfactuals saved file
                                }  # TODO: time allowing - i.e. end of day - add bounded perturbations (simple, check bounds and resample for values outside of the range) for better rules
            explainer_settings.append(current_settings)
            explainer_names.append(f'dist-{distribution}_'
                                   f'bm-{balancing_method}_'
                                   f'cm-{clustering_method}_'
                                   f'np-{1000}_'
                                   f'nb-{5}')
           # return explainer_settings, explainer_names

    else:
        explainer_settings = EXPLAINER_SETTINGS[explainer]
        explainer_names = EXPLAINER_NAMES[explainer]

    return explainer_settings, explainer_names
