'''
This script contains code that extends barbe to use counterfactuals.
The extensions add a method to BARBE for requesting k-counterfactuals and
 an object that handles most of the backend requirements.

TODO: implement all five (5) variations of counterfactual generation
    1) pick rules until BARBE says class changes - no tuning
    2) pick rules until BBox says class changes - no tuning
    3) pick rules/changes until both BARBE and BBox agree on new class - no tuning
    4) pick rules until BBox changes - tune values after each chosen rule
    5) pick rules until BARBE changes - tune values at the end so that the BBox agrees

TODO: test each implementation with variations on how the rules are selected
    1) high importance: just base choice of new rules on if the importance was the highest
    2) high support: prefer rules that occur frequently
    3) high confidence: prefer rules that are more likely to yield a change
    4) feature importance: choose the rule to use based on the average importance of the features in it

TODO: study the impacts of the number of perturbations
    1) 100 (2)
    2) 250 (6)
    3) 500 (3)
    4) 750 (7)
    5) 1000 (1)
    6) 2500 (5)
    7) 5000 (4)

'''

import barbe.explainer
import pandas as pd
import numpy as np
import re
from collections import defaultdict
from barbe.explainer import BARBE
import datetime

def is_numeric(x):
    try:
        float(x)
    except:
        return False
    return True


class RuleGuidedCounterfactual:
    __doc__ = '''
        Purpose: Suggests modification of input data to change classification. Used and managed by BARBE explainer.

        Input: simple_distance (boolean) -> whether to use only simple distance comparison (no scale used).
                | Default: True
            '''

    def __init__(self, rule_selection_criteria='surrogate-criterion', average_criteria_on_features=True,
                 tuning='condition-based', end_condition='both', rule_reuse='drop-all', feat_scales=None,
                 distance_calculator=None):
        self._tuning_granularity = 10
        self._simple_distance = None  # want to break if still used

        self._distance_matrix = None
        self._importance_sort = None  # want to break if still used
        # vector with importance values based on p-value * confidence

        self._rule_selection_criteria = rule_selection_criteria  # how to order the rules
        self._average_criteria_on_features = average_criteria_on_features  # selection on feature metrics
        self._tuning = tuning  # when to make minute adjustments
        self._end_condition = end_condition  # when to stop and consider it done
        self._rule_reuse = rule_reuse  # after each counterfactual which rules are considered "used"

        self._explainer_interpreted_names = None
        self._importance_vector = None
        self._importance_counterfactuals = False
        self._all_rules = None
        self._rule_classes = None
        self._feat_scales = feat_scales
        self._explainer = None
        # key in the form [1, 2, 3, 1, 2, 1, 1, 1, ...]
        #                  binned         category
        self._position_key = None
        self._original_data = None

        self._distance_calculator = distance_calculator
        # used in optimization
        self._lambda_distance = 1
        self._lambda_diversity = 0.5

    def _calculate_optimization_metric(self, current_counterfactual, original_sample, found_counterfactuals):
        if current_counterfactual is None:
            return None
        distance = self._calculate_distance(current_counterfactual, original_sample)
        diversity = np.sum([self._calculate_distance(f_counter, original_sample)
                            for f_counter in found_counterfactuals])
        return (self._lambda_distance * distance) - ((self._lambda_diversity/len(found_counterfactuals)) * diversity)

    def _calculate_distance(self, new_data, old_data):
        distance = 0
        if self._distance_calculator is not None:
            # sum_of_scaled_distance in evaluation_metrics
            distance = self._distance_calculator.sum_of_scaled_distance(new_data, old_data, None)
        return distance

    def _calculate_distance_matrix(self):
        self._distance_matrix = self._position_key
        j = 0
        for i in range(len(self._position_key)):
            if i + 1 < len(self._position_key) and self._position_key[i] <= self._position_key[i + 1]:
                self._position_key[i] = j
            else:
                self._position_key[i] = j
                j += 1

        self._position_key[-1] = j - 1

    def _calculate_importance_vector(self):
        if self._simple_distance:
            self._importance_vector = [1 for _ in range(len(self._position_key))]
        else:
            pass

    def _get_rule_pval(self, rule):
        return rule[4]

    def _get_rule_text(self, rule):
        return re.sub('->.*', '', rule[0])

    def _get_rule_class(self, rule):
        return rule[1]

    def _get_rule_len(self, rule):
        return len(rule[0].split(','))


    def _get_rule_check(self, rule, data_enc, check_type='applicable'):
        rule_enc = rule[0]
        #rule_enc = rule_enc[:(len(rule_enc)//2)] | rule_enc[(len(rule_enc)//2):]
        data_enc = data_enc.copy().reshape((1, -1))[0][:len(rule_enc)]
        #print(rule_enc)
        #print(data_enc)
        #print("CHECK LEFT: ", np.sum(rule_enc & data_enc))
        #print("CHECK RIGHT: ", np.sum([np.any(rule_enc[np.array(self._feature_map[:len(rule_enc)]) == i] == 1) for i in range(1, np.max(self._feature_map)+1)]))
        #print(rule_enc[self._feature_map == 1])
        #print(self._feature_map)
        #print(np.any(rule_enc[self._feature_map == 1] == 1))
        if check_type == 'applicable':
            return np.sum(rule_enc & data_enc) == np.sum([np.any(rule_enc[np.array(self._feature_map[:len(rule_enc)]) == i] == 1) for i in range(1, np.max(self._feature_map)+1)])
        elif check_type == 'number':
            return np.sum(rule_enc & data_enc)
        elif check_type == 'near-app':
            return np.sum(rule_enc) - np.sum(rule_enc & data_enc) <= 2 and np.sum(rule_enc) >= 1

        return np.any(rule_enc & data_enc)

    def _rule_importance_value(self, rule, criteria_func):
        rule_text = self._ac_surrogate._rule_translation(rule[0])
        feat_importance = self._explainer._explanation
        importance_sum = 1
        n_rules_in_importance = 0
        for feat, imp in feat_importance:
            if feat in rule_text:
                n_rules_in_importance += 1
                importance_sum += abs(imp)

        return (importance_sum/(n_rules_in_importance + 1))*criteria_func(rule)

    def _split_sort_classes(self, all_rules):
        # splits the rules based on class and then sorts the smaller lists
        class_dict = dict()
        for rule in all_rules:
            rule_c = self._get_rule_class(rule)
            if rule_c not in class_dict.keys():
                class_dict[rule_c] = list()
            class_dict[rule_c].append(rule)

        if self._rule_selection_criteria == 'support':
            sort_key_a = self._get_rule_support
        elif self._rule_selection_criteria == 'confidence':
            sort_key_a = self._get_rule_confidence
        elif self._rule_selection_criteria == 'significance':
            sort_key_a = self._get_rule_pval
        elif self._rule_selection_criteria == 'surrogate-criterion':
            sort_key_a = lambda x: self._get_rule_pval(x)*self._get_rule_confidence(x)

        if self._average_criteria_on_features:
            sort_key = lambda x: abs(self._rule_importance_value(x, sort_key_a))
        else:
            sort_key = lambda x: abs(sort_key_a(x))

        for c_val in class_dict.keys():
            class_dict[c_val].sort(key=sort_key, reverse=True)
        return class_dict

    def fit(self, explainer, feat_scales=1, importance_counterfactuals=False, prioritize_importance=False):
        """
        Input: rules (list<(enc_vec, cls, log(pval), 0)>) -> rules learned by BARBE.
               position_key (list<+int>)                      -> keys that show which feature each encoded value is.

        Purpose:

        Output:
        """
        self._importance_sort = prioritize_importance
        self._explainer = explainer
        # get the encoding used by the explainer for other purposes
        self._explainer_interpreted_names = self._explainer._perturber.get_encoded_feature_names()
        self._importance_counterfactuals = importance_counterfactuals
        self._ac_surrogate = explainer.get_surrogate_model()
        rules = self._ac_surrogate.get_all_rules(raw_rules=True, negation_as_or=True)

        self._feature_scales = feat_scales
        self._rule_classes = self._split_sort_classes(rules)

        prev_feature = None
        feat_count = 0
        self._feature_map = list()
        for enc_name in self._ac_surrogate._oh_enc.get_feature_names_out():
            curr_feature = enc_name.split('_')[0]
            if curr_feature != prev_feature:
                feat_count += 1
            prev_feature = curr_feature
            self._feature_map.append(feat_count)

        if self._ac_surrogate._use_negative_rules:
            self._feature_map += self._feature_map

    def _get_applicable_rules(self, data_enc, cutoff_log_thresh=0):
        applicable_rules = dict()
        for rule_class in self._rule_classes.keys():
            applicable_rules[rule_class] = list()
            for rule in self._rule_classes[rule_class]:
                pval = self._get_rule_pval(rule)*self._get_rule_confidence(rule)
                if pval < cutoff_log_thresh and self._get_rule_check(rule, data_enc):
                    applicable_rules[rule_class].append(rule)

        return applicable_rules

    def _get_rule_confidence(self, rule):
        return rule[3]


    def _get_rule_support(self, rule):
        return rule[2]

    def _get_pval_totals(self, applicable_rules):
        pval_totals = defaultdict(int)

        for rule_class in applicable_rules.keys():
            pval_totals[rule_class] = 0
            for rule in applicable_rules[rule_class]:
                pval_totals[rule_class] += self._get_rule_pval(rule)*self._get_rule_confidence(rule)
        return pval_totals

    def _get_highest_class(self, pval_totals):
        highest_pval = 0
        highest_class = None
        for rule_class in pval_totals.keys():
            if highest_pval - pval_totals[rule_class] > 0:
                highest_class = rule_class
                highest_pval = pval_totals[rule_class]

        return highest_class

    def _get_feature_mask(self, single_rule_index):
        #if single_rule_index >= len(self._feature_map):
        #    single_rule_index = single_rule_index - len(self._feature_map)

        value_to_map = self._feature_map[single_rule_index]
        return (np.array(self._feature_map) == value_to_map)

    def _naive_replacement_applicable_impact(self, single_rule_index, applicable_rules, highest_class, new_class):
        impact_value = 0
        impact_positive = 0
        impact_negative = 0
        feature_masks = None
        if single_rule_index is not None:
            feature_masks = self._get_feature_mask(single_rule_index)

        for rule in applicable_rules[highest_class]:
            rule_item_check = True
            if single_rule_index is not None:
                rule_item_check = self._get_rule_check(rule, feature_masks, check_type='any')

            if rule_item_check:
                impact_value += self._get_rule_pval(rule)
                impact_positive += 1

        for rule in applicable_rules[new_class]:
            rule_item_check = True
            if single_rule_index is not None:
                rule_item_check = self._get_rule_check(rule, feature_masks, check_type='any')

            if rule_item_check:
                impact_value -= self._get_rule_pval(rule)
                impact_negative += 1

        return (impact_value,
                f'caused positive change in {impact_positive} rules and only hurt {impact_negative} rules')

    def _get_rule_distance(self, rule):
        # use the input distance values along with knowledge of categorical and not to
        #  adjust the prospective p-value (needs to be very good to warrant going far)
        pass

    def _naive_find_impacts(self, data_row, best_item, item_mask, check_class, class_sign,
                            impact_dict=None, change_dict=None):
        if impact_dict is None:
            impact_dict = dict()

        #item_mask[:(len(item_mask) // 2)] = item_mask[:(len(item_mask) // 2)] | ~item_mask[(len(item_mask) // 2):]
        #item_mask[(len(item_mask) // 2):] = 1

        for rule in self._rule_classes[check_class]:
            # TODO: adjust near-app
            #print("MASK:", item_mask + (data_row & ~item_mask))
            #print("RULE: ", rule)
            #adjusted_mask = item_mask + (data_row & ~item_mask)
            #adjusted_mask[(len(adjusted_mask) // 2):] = 0
            #rule
            feature_matters = self._get_rule_check(rule, item_mask + (data_row & ~item_mask), check_type='near-app')
            if feature_matters:
                #rule_values = rule[0]
                #rule_values[:len(rule_values)//2] = rule_values[:len(rule_values)//2] | rule_values[len(rule_values)//2:]
                #print("BOTH:", rule[0] & item_mask)
                index_set = np.where(rule[0] & item_mask)[0]
                #index_set = index_set % (len(item_mask)//2)
                #print("Index:", index_set)
                if len(index_set) > 0:
                    #index_set = index_set[0]
                    # if a value is more that len(item_mask)//2 then we get the neighbors of it and add value to each of those...
                    for ind in index_set:
                        if ind % self._ac_surrogate.get_negation_index() not in impact_dict.keys():
                            impact_dict[ind % self._ac_surrogate.get_negation_index()] = 0
                        if ind > self._ac_surrogate.get_negation_index():
                            individual_mask = self._get_feature_mask(ind)
                            individual_mask[ind % self._ac_surrogate.get_negation_index()] = False
                            where_indicate = np.argwhere(individual_mask[:self._ac_surrogate.get_negation_index()])
                            #print(where_indicate, len(item_mask), (len(item_mask)//2), ind % (len(item_mask)//2),  individual_mask)
                            for where_index in where_indicate:
                                if where_index[0] not in impact_dict.keys():
                                    impact_dict[where_index[0]] = 0
                                #print(where_index)
                                impact_dict[where_index[0]] += class_sign(self._get_rule_pval(rule))
                            impact_dict[ind % self._ac_surrogate.get_negation_index()] -= class_sign(self._get_rule_pval(rule))
                        else:
                            impact_dict[ind % self._ac_surrogate.get_negation_index()] += class_sign(self._get_rule_pval(rule))

        return impact_dict

    def _naive_replacement_all_impact(self, data_row, best_item, applicable_rules, highest_class, new_class):
        current_unlisted_features = list()
        rule_mask = self._get_feature_mask(best_item)
        possible_changes = dict()

        # get feature changes in list that would make data_row be put into highest_class
        feature_impacts = self._naive_find_impacts(data_row,
                                                   best_item,
                                                   rule_mask,
                                                   highest_class,
                                                   lambda x: -x)

        # find feature combinations that would put data_row into desired class
        # TODO: call to ideally the surrogate here (passed when fitting to extract encoder for changes
        #  (which BARBE will not handle))
        # TODO: the encoder should always handle this operation of checking input against rules -> or something else
        # TODO: the encoder should have the option to rough translate in order to know what the applied rule is during
        #  debugging
        feature_impacts = self._naive_find_impacts(data_row,
                                                   best_item,
                                                   rule_mask,
                                                   new_class,
                                                   lambda x: x,
                                                   impact_dict=feature_impacts)

        #print(feature_impacts, best_item, len(data_row))
        # IAIN NEW
        if best_item not in feature_impacts.keys():
            feature_impacts[best_item] = 0

        best_impact = feature_impacts[best_item]
        best_change = None
        # add nearest change later
        ordered_keys = list(feature_impacts.keys())
        ordered_keys.sort(key=lambda x: abs(x - best_item))
        for i in ordered_keys:
            if feature_impacts[i] < best_impact:
                best_impact = feature_impacts[i]
                best_change = i

        if best_change is not None:
            long_reason = (f'feature {best_change} has associated rules totalling pval {best_impact}'
                           f' where {best_item} has pval {feature_impacts[best_item]}')
        else:
            rule_mask[best_item] = 0
            best_change = np.where(rule_mask)[0][0]
            if best_change not in feature_impacts.keys() and best_impact > 0:
                best_impact = -best_impact
                long_reason = f'nothing was better than {best_item} so it was removed'
            else:
                long_reason = f'nothing was better than {best_item}'
                best_change = None

        return best_impact, best_change, long_reason

    def _get_rule_index(self, enc_rule):
        enc_rule = enc_rule[0]
        enc_rule = enc_rule[:self._ac_surrogate.get_negation_index()] | ~enc_rule[self._ac_surrogate.get_negation_index():]
        enc_rule[self._ac_surrogate.get_negation_index():] = 0
        return np.where(enc_rule[0])

    def _find_naive_replacement_rule(self, data_row, applicable_rules, highest_class, new_class, rule_changes):
        replacement_rule = None
        replacement_reason = ''
        feature_to_change = ''
        rule_pos = 0
        best_item = None
        # get the current value (choose any that is better)
        best_impact, _ = self._naive_replacement_applicable_impact(None,
                                                                   applicable_rules,
                                                                   highest_class,
                                                                   new_class)
        original_impact = best_impact
        best_reason = ''
        impact_value = None
        best_long_impact = 0
        #print("IN REPLACEMENT: ", len(applicable_rules[highest_class]))
        while rule_pos < len(applicable_rules[highest_class]):
            best_item = None
            rule_current = applicable_rules[highest_class][rule_pos]
            rule_index = self._get_rule_index(rule_current)[0]

            for single_rule_index in rule_index:
                # TODO: make this check the order of the change
                #if np.any([rule_index != used_index[0] for used_index, _ in rule_changes]):
                #    pass
                    #print('OVERLAPPING CHANGES')
                    #print([rule_index != used_index[0] for used_index, _ in rule_changes])
                    #print(single_rule_index)
                    #print(rule_changes)
                if (len(rule_changes) == 0 or
                        np.all([rule_index != used_index[0] for used_index, _ in rule_changes])):
                    impact_value, impact_reason = self._naive_replacement_applicable_impact(single_rule_index,
                                                                                            applicable_rules,
                                                                                            highest_class,
                                                                                            new_class)
                    if best_impact - impact_value >= 0:
                        best_impact = impact_value
                        best_item = single_rule_index
                        best_reason = impact_reason

            if best_item is not None and best_impact <= original_impact:

                long_impact, long_change, long_reason = self._naive_replacement_all_impact(data_row,
                                                                                           best_item,
                                                                                           applicable_rules,
                                                                                           highest_class,
                                                                                           new_class)
                if long_change is not None and long_impact < best_long_impact:
                    best_long_impact = long_impact
                    replacement_rule = (best_item, long_change)
                    replacement_reason = long_reason
                #print("IMPACT: ", best_impact, long_impact)
            rule_pos += 1

        return replacement_rule, replacement_reason

    def _rule_restricted(self, rule, data_row, restricted_features):
        # check if the rule contains a feature that is restricted and does not currently apply
        # check that the feature is in the rule
        # TODO: make all of these into get calls or for some manage them from the object
        feature_names = self._explainer._feature_names
        feature_order = self._ac_surrogate._new_feature_order
        rule_text = self._ac_surrogate._rule_translation(rule[0])
        for feat in restricted_features:
            if feat in rule_text:
                # if it is in the rule check that the rule in that position currently applies
                i = np.where(np.array(feature_names) == feat)[0][0]
                ii = np.where(np.array(feature_order) == i)[0][0]
                #print(i)
                #print(ii)
                #print(feat)
                #print(feature_names)
                #print(feature_order)
                mask = self._get_feature_mask(ii)
                if len(mask.shape) > 1:
                    if mask.shape[0] == 1:
                        mask = mask.reshape((-1,1))
                if len(data_row.shape) > 1:
                    if data_row.shape[0] == 1:
                        data_row = data_row.reshape((-1,1))
                if not np.any(rule[0] & mask[:len(rule[0])] & data_row[:len(rule[0])]):  # none of the features indicated apply (so it must be changed)
                    return True

        return False  # nothing found that breaks rule of not changing the value

    def _find_replacement_rule(self, data_row, applicable_rules, highest_class, new_class, rule_changes,
                               current_sample_rules,
                               selection_approach='naive', restricted_features=None):
        if restricted_features is None:
            restricted_features = []

        i = 0
        current_check = self._rule_classes[new_class][0]
        #print("NUMBER OF RULES: ", len(self._rule_classes[new_class]))
        #print("ALL TO CHECK: ", self._rule_classes[new_class])
        #print("ALL PREVIOUSLY APPLIED: ", rule_changes)
        # look for rules until a valid option is found
        while ((any([str(current_check) == str(app) for app in applicable_rules[new_class]])
               or any([str(current_check) == str(used) for used in rule_changes]) or
               self._rule_restricted(current_check, data_row, restricted_features) or
                not self._check_overlap(current_check, current_sample_rules)) and
               (
                i < len(self._rule_classes[new_class])
               )):
            #print("CURRENT CHECK: ", current_check)
            #print("CURRENT APPLIED: ", rule_changes)

            i += 1
            if i < len(self._rule_classes[new_class]):
                current_check = self._rule_classes[new_class][i]

        if i == len(self._rule_classes[new_class]):
            current_check = None
        #print("RETURNING: ", current_check)
        return current_check, ""

    def _get_feature_correlation(self, feat_1, feat_2):
        # call BARBE and get the correlation between features 1 and 2
        #print(feat_1, feat_2)
        #print(self._explainer_interpreted_names)
        pos_1 = np.where(np.array(self._explainer_interpreted_names) == feat_1)[0]
        pos_2 = np.where(np.array(self._explainer_interpreted_names) == feat_2)[0]
        cov = self._explainer._perturber.get_cov()
        #print(cov)
        var_1 = cov[pos_1, pos_1]
        var_2 = cov[pos_2, pos_2]
        cov_1_2 = cov[pos_1, pos_2]
        #print(var_1, var_2, cov_1_2)
        return cov_1_2/np.sqrt(var_1*var_2)

    def _recursive_optimization(self, current_options_tuning, bbmodel, wanted_class, current_running_modifications,
                                n_source_ops=1):
        #print("In Recursive Function")
        #print(current_options_tuning)
        #print(wanted_class)
        #print(current_running_modifications)
        if len(current_options_tuning.keys()) == 0 or n_source_ops > 1000 or n_source_ops <= 0:  # use the split value cubed
            if str(bbmodel.predict(current_running_modifications)[0]) == wanted_class:
                return current_running_modifications
            return None
        for feat in current_options_tuning.keys():
            for i in range(len(current_options_tuning[feat])):
                next_options = dict()
                for other_feat in current_options_tuning.keys():
                    # check relationship
                    if other_feat != feat:
                        correlation = self._get_feature_correlation(feat, other_feat)
                        if len(correlation) > 0:
                            correlation = correlation[0]
                            next_options[other_feat] = current_options_tuning[other_feat][int(i*abs(correlation)//1):
                                                                                          int((i + abs(correlation) *
                                                                                           len(current_options_tuning[other_feat]) *
                                                                                           (1 - (i - (i % 2) + 1) /
                                                                                            len(current_options_tuning[feat])) +
                                                                                           1)//1)].copy()
                            if correlation < 0:
                                for j in range(1, len(next_options[other_feat]), 2):
                                    prev_val = next_options[other_feat][j - 1]
                                    next_options[other_feat][j - 1] = next_options[other_feat][j]
                                    next_options[other_feat][j] = prev_val

                current_running_modifications[feat] = current_options_tuning[feat][i]
                next_source_ops = n_source_ops
                if len(next_options.keys()) > 0:
                    next_source_ops *= len(next_options[list(next_options.keys())[0]])
                possible_solution = self._recursive_optimization(next_options, bbmodel, wanted_class,
                                                                 current_running_modifications,
                                                                 n_source_ops=next_source_ops)
                if possible_solution is not None:
                    return possible_solution

        return None

    def _check_overlap(self, new_rule, current_rules):
        # NEW: used to check if the new rule is valid. Returns false if a condition cannot be simultaneously
        #  met by all the rules to be used.
        #print("OVERLAP CHECK:", current_rules, "| NEW:", new_rule)
        current_feature = self._feature_map[0]
        at_least_one_value = False
        all_none = True
        current_rules = current_rules.copy()
        current_rules.append(new_rule)
        for ind in range(len(new_rule)):
            to_set_value = None
            if current_feature != self._feature_map[ind]:
                current_feature = self._feature_map[ind]
                if not all_none and not at_least_one_value:
                    #print("CHECK FALSE")
                    return False
                at_least_one_value = False
                all_none = True
            for rule_change in current_rules:
                if rule_change[0][ind] is not None and rule_change[0][ind] == 0:
                    to_set_value = 0
                elif to_set_value is None and rule_change[0][ind] == 1:
                    to_set_value = 1

            if to_set_value is not None and to_set_value != 0:
                all_none = False
            if to_set_value == 1:
                at_least_one_value = True

        if not all_none and not at_least_one_value:
            #print("CHECK FALSE")
            return False
        #print("CHECK TRUE")
        return True

    def _tune_rule_change(self, enc_data, rule_change_list, changed_features,
                          prev_adjustments=None, bbmodel=None, wanted_class=None,
                          final_tuning=False, original_data=None, current_counterfactuals=None):
        self._feature_scales = self._explainer._perturber.get_scale()
        original_columns = self._original_data.columns
        changed_features = [original_columns[int(feat[1:])] for feat in changed_features]
        decoded_modification = self._ac_surrogate._decode(enc_data, as_pd=True)
        if current_counterfactuals is None:
            current_counterfactuals = list()
        #print(changed_features)
        #print(self._original_data.columns)
        # get the encoded data into its regular form
        # apply existing adjustments (if they exist)
        # go through each feature modified by the rule changes and adjust them by stepping through
        #  10 intervals inside of the range of the new brackets. Keep going until the black-box
        #  changes class or we run out of options.
        # If the black-box changes class then do further tuning to reduce the changes as much as
        #  possible for the rules changes.
        adjustments = prev_adjustments
        decoded_data = self._ac_surrogate._decode(enc_data, as_pd=True)
        if ((self._tuning == 'condition-based' and self._end_condition == 'black-box' and not final_tuning) or
                (self._tuning == 'condition-based' and self._end_condition != 'black-box' and final_tuning)):
            if adjustments is not None:
                #print("CHANGED FEATURES CHECK:", changed_features)
                for feat in adjustments.columns:
                    if feat not in changed_features:
                        decoded_data[feat] = adjustments[feat].values[0]
            # find the other ends of the range
            enc_data_lower_bracket = enc_data.copy()[0]
            enc_data_higher_bracket = enc_data.copy()[0]
            for i in range(len(enc_data[0])):
                if enc_data[0][i] == 1:
                    if i > 0 and self._feature_map[i-1] == self._feature_map[i]:
                        enc_data_lower_bracket[i] = 0
                        enc_data_lower_bracket[i - 1] = 1
                    if i < (len(enc_data[0]) - 1) and self._feature_map[i+1] == self._feature_map[i]:
                        enc_data_higher_bracket[i] = 0
                        enc_data_higher_bracket[i + 1] = 1

            data_lower_brackets = self._ac_surrogate._decode(np.array([enc_data_lower_bracket]), as_pd=True)
            data_higher_brackets = self._ac_surrogate._decode(np.array([enc_data_higher_bracket]), as_pd=True)

            #print(self._feature_map)
            #print(data_lower_brackets)
            #print(data_higher_brackets)

            #print("RULE CHANGE: ", rule_change_list)
            #print("ORIGINAL ENCODING: ", enc_data)
            current_options_tuning = dict()
            possible_rule = list()
            # get all agreeing positions of the rules
            if isinstance(rule_change_list[0], tuple):
                rule_change_list = [rule[0] for rule in rule_change_list]

            for ind in range(len(rule_change_list[0])):
                to_set_value = None
                #print("TUNING CHANGES: ", rule_change_list)
                for rule_change in rule_change_list:
                    if rule_change[ind] is not None and rule_change[ind] == 0:
                        to_set_value = 0
                    elif to_set_value is None and rule_change[ind] == 1:
                        to_set_value = 1
                possible_rule.append(to_set_value)

            # replace the list with the single full covering rule and solve for that
            rule_change_list = [np.array(possible_rule)]
            for rule_change in rule_change_list:
                #print(rule_change[0])
                for ind in np.where(rule_change == 1)[0]:  # modify the rule for each feature...
                    #print(ind)
                    #print(enc_data[0][ind])
                    if enc_data[0][ind] == 1:  # check that the position of the rule is still used
                        feature_name = data_lower_brackets.columns[self._ac_surrogate._new_feature_order[self._feature_map[ind] - 1]]
                        # checks that the feature is not categorical
                        if feature_name in self._explainer_interpreted_names and feature_name:
                            # add to a pre-options list the overlapping part of the ranges
                            # read the cut points as start, end, start, end, etc...
                            #print(feature_name)
                            low_value = data_lower_brackets[feature_name].values[0]
                            high_value = data_higher_brackets[feature_name].values[0]

                            low_value += (high_value - low_value) / 5
                            high_value -= (high_value - low_value) / 5

                            cut_points = [low_value, high_value]
                            # place new boundaries at the high and low ends of the previously used points
                            for prev_used in current_counterfactuals:
                                if (prev_used[feature_name].values[0] != self._original_data[feature_name].values[0] and
                                        (low_value < prev_used[feature_name].values[0] < high_value)):
                                    cut_points.append(prev_used[feature_name].values[0])
                            cut_points = sorted(cut_points)
                            # get the feature's scale from BARBE
                            # TODO: just found this error which needs to be fixed and reran (originally was just high-value which would shoot past our value)
                            #  TODO: for counterfactuals the function should be: x - 3sigma(x-p)phi(x-p) - sigma(x-a)phi(x-a) - sigma(x-b)phi(x-b) - (1/2)sigma(x-(a+b)/2)phi(x-(a+b)/2)
                            all_points = list()
                            i = 0
                            while i < (len(cut_points) - 1):
                                points_to_check = [low_value + ((high_value - low_value) * i / (self._tuning_granularity//(len(cut_points)-1)))
                                                   for i in range(0, int((self._tuning_granularity + 1)//(len(cut_points)-1)))]
                                high_value = cut_points[i+1]
                                low_value = cut_points[i]

                                # move bounds in a bit
                                low_value += (high_value - low_value) / 5
                                high_value -= (high_value - low_value) / 5

                                relative_scale_ind = np.where(np.array(self._explainer_interpreted_names) == feature_name)
                                mu_val = self._original_data[feature_name].values[0]
                                sig_val = self._feature_scales[relative_scale_ind][0]**2
                                def phi(x, mu=mu_val, sigma=sig_val):
                                    return (1/(sigma*np.sqrt(2*np.pi)))*np.exp(-(1/2)*(((x-mu)/sigma)**2))
                                # put the point closer to the average, when the original value is outside within a range put the values closer to that side
                                #print("START: ", points_to_check)
                                # TODO: reduce the initial points about the current existing counterfactuals
                                #  At the end sort the final in rule counterfactuals by the diversity (put after alternate rules)
                                points_to_check = [point -
                                                   (point-mu_val)*(phi(point)**((sig_val*abs(point-mu_val)**2)/(abs(high_value-low_value)**2)))*(phi(high_value-sig_val)**((sig_val*abs((high_value-sig_val)-mu_val)**2)/(2*(abs(high_value-low_value))**2)))*(phi(mu_val, mu=low_value+sig_val)**((sig_val*abs(mu_val-(low_value+sig_val))**2)/(2*(abs(high_value-low_value))**2))) -
                                                   (point-high_value)*(phi(point, mu=high_value)**((sig_val*abs(point-high_value)**2)/(2*(abs(high_value-low_value)**2))))*(phi(high_value+sig_val)**((sig_val*(abs((high_value+sig_val)-mu_val)**2))/(abs(high_value-low_value+2*sig_val)**2))) -
                                                   (point-low_value)*(phi(point, mu=low_value)**((sig_val*abs(point-low_value)**2)/(2*(abs(high_value-low_value)**2))))*(phi(low_value-sig_val)**((sig_val*(abs((low_value-sig_val)-mu_val)**2))/(abs(high_value-low_value+2*sig_val)**2)))# by the fraction of nearness
                                                   for point in points_to_check]
                                all_points.extend(points_to_check)
                                i += 1
                            # start each based on how close they are to the data we are using
                            #print("END: ", points_to_check)
                            #print("REF: ", mu_val)
                            #print(points_to_check)
                            if feature_name not in current_options_tuning.keys():
                                current_options_tuning[feature_name] = all_points
                            else:
                                current_options_tuning[feature_name].append(all_points)

                        else:
                            # add categorical features if the one used is negation
                            ind_rel_pos = int(ind - np.argwhere(np.array(self._feature_map) == self._feature_map[ind])[0][0])
                            #print("CATEGORICAL VALUES: ", self._ac_surrogate._categorical_features)
                            #print(self._feature_map)
                            #print(ind)
                            #print(np.argwhere(np.array(self._feature_map) == self._feature_map[ind]))
                            #print(ind_rel_pos)
                            #print(self._ac_surrogate._new_feature_order[self._feature_map[ind]-1])
                            #print(self._ac_surrogate._new_feature_order)
                            possible_value = self._ac_surrogate._categorical_features[self._ac_surrogate._new_feature_order[self._feature_map[ind]-1]][ind_rel_pos]
                            if possible_value not in [prev_used[feature_name].values[0] for prev_used in current_counterfactuals]:
                                if feature_name not in current_options_tuning.keys():
                                    current_options_tuning[feature_name] = list()
                                current_options_tuning[feature_name].append(possible_value)

            for feature_name in current_options_tuning.keys():
                if feature_name in self._explainer_interpreted_names:
                    relative_scale_ind = np.where(np.array(self._explainer_interpreted_names) == feature_name)
                    mu_val = self._original_data[feature_name].values[0]
                    sig_val = self._feature_scales[relative_scale_ind][0] ** 2
                    if len(current_counterfactuals) > 0:
                        distance_function = lambda x: (abs(x - decoded_data[feature_name].values[0]) / sig_val -
                                                       ((0.5 / len(current_counterfactuals)) *
                                                        np.sum([(abs(x -
                                                                     prev_used[feature_name].values[0])) / sig_val
                                                                for prev_used in current_counterfactuals])))
                    else:
                        distance_function = lambda x: abs(x - decoded_data[feature_name].values[0]) / sig_val
                    current_options_tuning[feature_name] = sorted(current_options_tuning[feature_name], key=distance_function)[:int(self._tuning_granularity)]

            #print("CURRENT OPTIONS: ", current_options_tuning)
            if len(current_options_tuning.items()) == 0:
                return None
            adjustments = self._recursive_optimization(current_options_tuning, bbmodel, wanted_class, decoded_data.copy())
                # print(decoded_data.values)
                # print(tuned_change.values)
        if adjustments is None:
            # give your best most recent result if you could not find a tuning which worked
            if decoded_data is None:
                adjustments = decoded_modification
            else:
                adjustments = decoded_data
        if ((self._tuning == 'condition-based' and self._end_condition == 'black-box' and not final_tuning) or
                (self._tuning == 'condition-based' and self._end_condition != 'black-box' and final_tuning)):
            return adjustments
        return None

    def _select_within_rules(self, enc_data, rule_change_list, changed_features, current_counterfactuals,
                             prev_adjustments=None, bbmodel=None, wanted_class=None,
                             final_tuning=False, original_data=None):
        # TODO: select another counterfactual within the existing rules that is the best distance from
        #  the existing counterfactual (highest diversity)
        # get the first two rule list (if available)
        # get a distinct counterfactual from each
        # keep the best counterfactuals, keep producing from the best rules until they are worse
        # ie. 1^ to 1 -> 2^ to 1 -> 3 to 1^ -> 3 to 2 ...
        # next rule once the second is better
        new_counterfactuals = list()
        new_rules = list()
        i = 1
        change_list_flat_tune = [rule_change[0] for rule_change in rule_change_list[i-1]]
        counter_1 = self._tune_rule_change(enc_data, change_list_flat_tune, changed_features,
                                           current_counterfactuals=current_counterfactuals,
                                           prev_adjustments=self._original_data.copy(),
                                           final_tuning=True,
                                           bbmodel=bbmodel,
                                           wanted_class=wanted_class)
        distance_1 = self._calculate_optimization_metric(counter_1, self._original_data.copy(),
                                                         current_counterfactuals + new_counterfactuals)
        rules_1 = rule_change_list[i - 1]
        while (len(new_counterfactuals) + len(current_counterfactuals)) < 5 and distance_1 is not None:
            distance_2 = None
            if len(rule_change_list) > i:
                change_list_flat_tune = [rule_change[0] for rule_change in rule_change_list[i - 1]]
                counter_2 = self._tune_rule_change(enc_data, change_list_flat_tune, changed_features,
                                                   current_counterfactuals=current_counterfactuals,
                                                   final_tuning=True,
                                                   prev_adjustments=self._original_data.copy(),
                                           bbmodel=bbmodel,
                                           wanted_class=wanted_class)
                distance_2 = self._calculate_optimization_metric(counter_2, self._original_data.copy(),
                                                                 current_counterfactuals + new_counterfactuals)
                rules_2 = rule_change_list[i]

            if distance_2 is not None:
                if distance_1 < distance_2:
                    new_counterfactuals.append(counter_1)
                    new_rules.append(rules_1)
                    change_list_flat_tune = [rule_change[0] for rule_change in rule_change_list[i - 1]]
                    counter_1 = self._tune_rule_change(enc_data, change_list_flat_tune, changed_features,
                                                       current_counterfactuals=current_counterfactuals,
                                                       final_tuning=True,
                                                       prev_adjustments=self._original_data.copy(),
                                           bbmodel=bbmodel,
                                           wanted_class=wanted_class)
                    distance_1 = self._calculate_optimization_metric(counter_1, self._original_data.copy(),
                                                                     current_counterfactuals + new_counterfactuals)
                else:
                    i += 1
                    new_counterfactuals.append(counter_2)
                    new_rules.append(rules_2)
                    change_list_flat_tune = [rule_change[0] for rule_change in rule_change_list[i - 1]]
                    counter_1 = self._tune_rule_change(enc_data, change_list_flat_tune, changed_features,
                                                       current_counterfactuals=current_counterfactuals,
                                                       final_tuning=True,
                                                       prev_adjustments=self._original_data.copy(),
                                           bbmodel=bbmodel,
                                           wanted_class=wanted_class)
                    distance_1 = self._calculate_optimization_metric(counter_1, self._original_data.copy(),
                                                                     current_counterfactuals + new_counterfactuals)
                    rules_1 = rules_2
            else:
                new_counterfactuals.append(counter_1)
                new_rules.append(rules_1)
                change_list_flat_tune = [rule_change[0] for rule_change in rule_change_list[i - 1]]
                counter_1 = self._tune_rule_change(enc_data, change_list_flat_tune, changed_features,
                                                   current_counterfactuals=current_counterfactuals +
                                                                           new_counterfactuals,
                                                   prev_adjustments=self._original_data.copy(),
                                           bbmodel=bbmodel,
                                           wanted_class=wanted_class)
                distance_1 = self._calculate_optimization_metric(counter_1, self._original_data.copy(),
                                                                 current_counterfactuals + new_counterfactuals)

        return new_counterfactuals, new_rules

    def _apply_rule_change(self, enc_data, rule_change, adjustments=None, bbmodel=None, wanted_class=None):
        # TODO: add a check for the adjustment time and the current end criterion
        #  how to tune: take the current values being modified in a range and play with each range
        mask_group_change = list()
        modified_features = list()
        modified_index = list()

        #print("START REAL TUNING: ", self._ac_surrogate._decode(enc_data, as_pd=True).values)
        applied_positions = list()
        for ind in np.where(rule_change[0] == 1)[0]:
            # find the features being changed
            if self._feature_map[ind] not in applied_positions:
                applied_positions.append(self._feature_map[ind])
                mask_index = self._get_feature_mask(ind)
                #print("SHOULD I APPLY?")
                #print(ind)
                #print(mask_index)
                #print(np.argwhere(enc_data[0, mask_index] == 1)[0])
                #print(np.argwhere(enc_data[0, mask_index] == 1)[0] + np.where(mask_index)[0][0])
                prev_ind = np.argwhere(enc_data[0, mask_index] == 1)[0][0] + np.where(mask_index)[0][0]

                if ind % self._ac_surrogate.get_negation_index() != prev_ind:
                    if str(mask_index) not in mask_group_change:
                        mask_group_change.append(str(mask_index))
                        enc_data[:, mask_index] = 0
                        if ind >= self._ac_surrogate.get_negation_index():
                            if mask_index[prev_ind + 1] and rule_change[0][prev_ind + 1] == 0:
                                new_ind = prev_ind + 1
                            elif mask_index[prev_ind - 1] and rule_change[0][prev_ind - 1] == 0:
                                new_ind = prev_ind - 1
                            else:
                                new_ind = None
                        else:
                            new_ind = ind

                        if new_ind is not None:
                            # apply change as a simple selection
                            enc_data[:, new_ind] = 1
                            enc_feature_name = self._ac_surrogate._oh_enc.get_feature_names_out()[new_ind].split('_')[0]
                            modified_features.append(enc_feature_name)
                            modified_index.append(new_ind)
                            if enc_data.shape[1] > self._ac_surrogate.get_negation_index():
                                mask_index[:self._ac_surrogate.get_negation_index()] = False
                                enc_data[:, mask_index] = 1
                                enc_data[:, new_ind + self._ac_surrogate.get_negation_index()] = 0
                        else:
                            mask_group_change.pop()
                    else:
                        pass

        #print("BEFORE REAL TUNING: ", self._ac_surrogate._decode(enc_data, as_pd=True).values)
        if adjustments is None:
            adjustments = self._original_data.copy()
        new_adjustments = self._tune_rule_change(enc_data, [rule_change], modified_features,
                                                 prev_adjustments=adjustments, bbmodel=bbmodel,
                                                 wanted_class=wanted_class)
        #print("POST REAL TUNING: ", new_adjustments)
        #print("WAS SOMETHING BROKEN: ", self._ac_surrogate._decode(enc_data, as_pd=True).values)
        if new_adjustments is not None:
            adjustments = new_adjustments

        return enc_data, adjustments, modified_features

    def _get_rule_changes(self, enc_data, bbmodel, in_class, new_class, applicable_rules, prev_applicable_rules,
                          rule_changes_list, restricted_features=None, running_counterfactuals=None):
        if restricted_features is None:
            restricted_features = []
        new_data = enc_data.copy()
        rule_changes = list()
        pval_totals = self._get_pval_totals(applicable_rules)
        highest_class = in_class
        n_loops = 0
        #print("TRYING TO GET RULE CHANGES = OLD: ", pval_totals[highest_class],
        #      " | NEW: ", pval_totals[new_class])

        rule_changes_flat = list()
        for list_change in rule_changes_list:
            rule_changes_flat += list_change

        replacement_rule = list()

        complete_check = False
        other_adjustments = None
        new_adjustments = None
        while n_loops < 5 and (not complete_check) and replacement_rule is not None:
            #print(f'{datetime.datetime.now().time()} | Find replacements attempt ({n_loops}) attempted ({len(rule_changes_flat)}) rules before this...', flush=True)
            #print(new_data)
            # passing the applicable rules means we can ignore the top rule and implement approaches here
            #  candidate_change_rule = applicable_rules[highest_class][0]
            # find the most similar rule in the new class (by features and distance)
            # naive approach considers the one rule alone, pass rule changes to not lose history
            replacement_rule, replacement_reason = self._find_replacement_rule(new_data,
                                                                               applicable_rules,
                                                                               highest_class,
                                                                               new_class,
                                                                               rule_changes_flat,
                                                                               rule_changes,
                                                                               selection_approach='naive',
                                                                               restricted_features=restricted_features)
            #print("REPLACED RULE: ", replacement_rule)
            modified_features = list()
            if replacement_rule is not None:
                rule_changes.append(replacement_rule)
                rule_changes_flat.append(replacement_rule)
                # change the data so the new rule applies
                new_data, other_adjustments, new_modified_features = self._apply_rule_change(new_data, replacement_rule,
                                                                                             adjustments=other_adjustments,
                                                                                             bbmodel=bbmodel,
                                                                                             wanted_class=new_class)
                modified_features += new_modified_features
                applicable_rules = self._get_applicable_rules(new_data)
                pval_totals = self._get_pval_totals(applicable_rules)
                highest_class = self._get_highest_class(pval_totals)

            if self._end_condition == 'surrogate':  # check that the surrogate changed class
                complete_check = (highest_class == new_class and
                                  pval_totals[highest_class] - pval_totals[new_class] >= 0)
            elif self._end_condition == 'black-box':  # check that the black box changed class
                complete_check = str(bbmodel.predict(self._ac_surrogate._decode(new_data, as_pd=True))[0]) == str(new_class)
            elif self._end_condition == 'both':  # check both changed class
                complete_check = (highest_class == new_class and
                                  str(bbmodel.predict(self._ac_surrogate._decode(new_data, as_pd=True))[0]) == str(new_class) and
                                  pval_totals[highest_class] - pval_totals[new_class] >= 0)

            if complete_check:
                tuning_rule_changes = [rule_change[0] for rule_change in rule_changes]
                # print("DATA pre-tune: ", self._ac_surrogate._decode(enc_data, as_pd=True).values)
                if other_adjustments is None:
                    other_adjustments = self._original_data.copy()
                new_adjustments = self._tune_rule_change(new_data, tuning_rule_changes, modified_features,
                                                         prev_adjustments=other_adjustments,
                                                         bbmodel=bbmodel,
                                                         wanted_class=new_class,
                                                         final_tuning=True,
                                                         current_counterfactuals=running_counterfactuals)
                other_adjustments = new_adjustments
                if new_adjustments is not None:
                    complete_check = str(bbmodel.predict(new_adjustments)[0]) == str(new_class)
                else:
                    new_adjustments = self._ac_surrogate._decode(new_data, as_pd=True)
                    complete_check = str(bbmodel.predict(new_adjustments)[0]) == str(new_class)

            n_loops += 1

        if replacement_rule is None:
            return False, None

        #if bbmodel.predict(self._ac_surrogate._decode(new_data, as_pd=True))[0] != new_class:
        #    return None, rule_changes
        #if other_adjustments is None:
        #    other_adjustments = self._ac_surrogate._decode(new_data, as_pd=True)
        #print("DATA post-tune: ", new_adjustments.values)
        #print(modified_features)
        #print(other_adjustments)
        #print(rule_changes)

        return new_adjustments, rule_changes

    def predict(self, in_data, bbmodel, new_class=0, n_counterfactuals=5, restricted_features=None):
        """
        Input: data_row (pandas DataFrame row) -> data row to find changes for.
               data_cls (int)                  -> class of row.
               new_class (int)                 -> desired new class.
                | Default: 0
        Purpose: Find applicable rules that need to be changed to try to change class.
        Output: new_data_row (pandas DataFrame row)    -> data row changed based on rules.
                rule_list (list<(rule_old, rule_new)>) -> rules that were changed and their replacements.
        """
        if restricted_features is None:
            restricted_features = list()
        in_class = str(self._ac_surrogate.predict(in_data.to_numpy().reshape((1, -1)))[0])
        enc_data = self._ac_surrogate._encode(in_data.to_numpy().reshape((1, -1)).copy())

        prev_applicable_rules = list()
        new_data_values_list = list()
        rule_changes_list = list()
        # we want to find rules that are close to current rules that apply to the data_row but have the opposite
        #  prediction we will then move to those rows
        #print("CALL APPLICABLE")
        applicable_rules = self._get_applicable_rules(enc_data)

        new_data = in_data.copy()
        self._original_data = in_data.copy()

        ignore_changes = list()  # include comments, what is this now in new context???
        prev_applicable_rules.append(applicable_rules)
        n_tries = 0
        prev_time = datetime.datetime.now().time()
        start_time = prev_time
        while n_tries < (n_counterfactuals + 5) and len(new_data_values_list) < n_counterfactuals and new_data is not False:
            #print(f'Parent process try ({n_tries})')
            new_data, rule_changes = self._get_rule_changes(enc_data, bbmodel,
                                                            in_class, new_class,
                                                            applicable_rules, prev_applicable_rules,
                                                            rule_changes_list,
                                                            restricted_features=restricted_features,
                                                            running_counterfactuals=new_data_values_list)

            if new_data is not None and new_data is not False:
                current_time = datetime.datetime.now().time()
                #print(f'Parent process found ({len(new_data_values_list) + 1} so far ({n_tries + 1}) attempts))')
                #print(f'-- started: {prev_time} | finished: {current_time}')
                prev_time = current_time
                #print("ORIGINAL DATA: ", self._original_data)
                #print("NEW DATA: ", new_data)
                #print(new_data.to_numpy())
                for feat in new_data.columns:  # fix any nan values
                    if pd.isna(new_data[feat].values[0]):
                        new_data[feat] = self._original_data[feat].values[0]
                new_applicable_rules = self._get_applicable_rules(self._ac_surrogate._encode(new_data.to_numpy()))
                new_data_values_list.append(new_data.copy())
                if len(rule_changes) != 0:
                    if self._rule_reuse == 'drop-all':
                        rule_changes_list.append([rule_reason for rule_reason in rule_changes])
                    elif self._rule_reuse == 'drop-first':
                        rule_changes_list.append([[rule_changes[0]]])
                prev_applicable_rules.append(new_applicable_rules)
            elif rule_changes is not None:
                if len(rule_changes) != 0:
                    ignore_changes.append(len(rule_changes))
                    if self._rule_reuse == 'drop-all':
                        rule_changes_list.append([rule_reason for rule_reason in rule_changes])
                    elif self._rule_reuse == 'drop-first':
                        rule_changes_list.append([[rule_changes[0]]])
                else:
                    new_data = False

            n_tries += 1

        #print("OTHER CHECKS: ")
        #print(len(new_data_values_list))
        #print(new_data)
        #print(n_counterfactuals)
        rule_changes_list = [rule_changes_list[i] for i in range(len(rule_changes_list)) if i not in ignore_changes]
        if 0 < len(new_data_values_list) < n_counterfactuals:
            #print("PRE EXTEND LENGTH: ", len(new_data_values_list))
            # use the rules that were passed to produce more diverse counterfactuals
            extra_counterfactuals, extra_rules = self._select_within_rules(enc_data, rule_changes_list,
                                                                           list(),
                                                                           new_data_values_list,
                                                                           bbmodel=bbmodel,
                                                                           wanted_class=new_class)
            #print("SELECTED WITHIN: ", extra_counterfactuals)
            new_data_values_list.extend(extra_counterfactuals)
            rule_changes_list.extend(extra_rules)

        #print(f'COMPLETED after ({n_tries}) found ({len(new_data_values_list)}) counterfactuals | began {start_time} | finished {datetime.datetime.now().time()}', flush=True)
        #print("FINAL COUNTER NUMBER: ", len(new_data_values_list))
        return (new_data_values_list, rule_changes_list)

# ************* END OF RuleGuidedCounterfactual ************* #


class CounterfactualBARBE(BARBE):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._counterfactual = RuleGuidedCounterfactual()

    def get_counterfactuals(self, data_row, bbmodel, wanted_class, n_counterfactuals=5,
                            importance_counterfactuals=False,
                            restricted_features=None, prioritize_importance=False, **kwargs):
        wanted_class = str(wanted_class)
        scale_list = self._perturber.get_scale()
        mean_list = self._perturber.get_means()
        scale_mean_list = [(scale_list[i], mean_list[i]) for i in range(len(scale_list))]
        # print(scale_mean_list)
        # assert False

        original_enc = self._surrogate_model._encode(data_row.to_numpy().reshape((1, -1)).copy())
        original_dec = self._surrogate_model._decode(original_enc)

        kwargs['feat_scales'] = scale_mean_list
        self._counterfactual = RuleGuidedCounterfactual(**kwargs)
        self._counterfactual.fit(self)
        return self._counterfactual.predict(data_row, bbmodel, new_class=wanted_class,
                                            n_counterfactuals=n_counterfactuals,
                                            restricted_features=restricted_features)
