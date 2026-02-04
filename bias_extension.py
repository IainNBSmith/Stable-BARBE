'''
TODO: use this file to join the stable and counterfactual extensions
TODO: add to or new experiment file that will get stability and run counterfactuals. It should also
 save all of the results like so:
        - Counterfactuals: ItemID, RepNum, CounterNum, data
            - where counter 0 is the original
        - Rules: ItemID, RepNum, CounterNum, RuleOrderNum (first (1) to last (n)), data (decoded or as bin ends)

'''
import pandas as pd

from counterfactual_extension import CounterfactualBARBE
from stable_extension import ClusterBalancedBARBE


class BiasDetectionBARBE(ClusterBalancedBARBE):
    __doc__ = """
        In Future: make this run the set of multiple tests and comparison that we set up. This current
         version is created to get results quickly.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def format_counterfactuals(self, data, counterfactuals, extra_details=None):
        #print("ALL COUNTERS: ", counterfactuals)
        if counterfactuals is None or len(counterfactuals[0]) < 1:
            return None
        if extra_details is None:
            extra_details = dict()
        # formats the counterfactuals into a pandas dataframe
        col_names = list(extra_details.keys()) + ['Counterfactual Number'] + list(counterfactuals[0][0].columns)
        formatted_data = pd.DataFrame()
        for key in extra_details.keys():
            formatted_data.loc[0, key] = extra_details[key]
        formatted_data.loc[0, 'Counterfactual Number'] = 'Original'
        for col in counterfactuals[0][0].columns:
            formatted_data.loc[0, col] = data[col].values[0]
        for i in range(1, len(counterfactuals[0]) + 1):
            for key in extra_details.keys():
                formatted_data.loc[i, key] = extra_details[key]

            formatted_data.loc[i, 'Counterfactual Number'] = i

            for col in counterfactuals[0][0].columns:
                formatted_data.loc[i, col] = counterfactuals[0][i-1][col].values[0]
            #formatted_data.loc[i, counterfactuals[0][0].columns] = counterfactuals[0][i]

        #print("FORMATTED DATA: ", formatted_data)
        return formatted_data

    def format_rules(self, counterfactuals, extra_details=None):
        #print("ALL COUNTERS: ", counterfactuals)
        if counterfactuals is None or len(counterfactuals[0]) < 1:
            return None
        if extra_details is None:
            extra_details = dict()
        # format the rules into a pandas dataframe
        col_names = list(extra_details.keys()) + ["Rule Number", "Details"] + list(counterfactuals[0][0].columns)
        formatted_rules = pd.DataFrame()
        running_tally = -1
        for i in range(len(counterfactuals[0])):
            rule_number = 0
            for rule in counterfactuals[1][i]:
                rule_number += 1
                running_tally += 1
                for col in col_names:
                    formatted_rules.loc[running_tally, col] = ''
                for key in extra_details.keys():
                    formatted_rules.loc[running_tally, key] = extra_details[key]

                formatted_rules.loc[running_tally, "Rule Number"] = rule_number
                #print("ITEM: ", rule)
                formatted_rules.loc[running_tally, "Details"] = str(rule[1:])
                new_item = self._surrogate_model._rule_translation(rule[0])
                for specific_item in new_item.split(","):
                    start = specific_item.find("'")
                    end = specific_item.find("'", start+1)
                    item_column = specific_item[(start+1):end]
                    formatted_rules.loc[running_tally, item_column] += specific_item
        #print("FORMATTED RULES: ", formatted_rules)
        return formatted_rules

    def get_counterfactuals(self, data_row, bbmodel, wanted_class, n_counterfactuals=5,
                            importance_counterfactuals=False,
                            restricted_features=None, prioritize_importance=False, **kwargs):
        return CounterfactualBARBE.get_counterfactuals(self, data_row, bbmodel, wanted_class,
                                                       n_counterfactuals=n_counterfactuals,
                                                       importance_counterfactuals=False,
                                                       restricted_features=None, prioritize_importance=False,
                                                       **kwargs)
