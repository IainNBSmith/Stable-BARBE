'''
This script contains code for each evaluation metric we will make use of in experiments.

'''
import random

import numpy as np
import numpy.random
import scipy.stats
from barbe.discretizer import CategoricalEncoder
from scipy.stats import multivariate_normal
from scipy.stats import pearsonr


class StabilityMetrics:
    def __init__(self, training_data, bbmodel):
        # probability density function, standard deviations, function to make all features numeric
        self._bbmodel = bbmodel
        self._encoder = CategoricalEncoder()
        self._input_feature_names = list(training_data.columns)
        training_data = self._encoder.fit_transform(training_data)
        self._means = np.mean(training_data.to_numpy(), axis=0)
        self._cov = np.cov(training_data.T)
        self._std = np.std(training_data)

        self._mad = np.median(np.abs(training_data.to_numpy() - np.median(training_data.to_numpy(), axis=0)),
                              axis=0)
        self._categorical_features = self._encoder.get_categorical_features()
        for column_name in training_data.columns:
            if (len(np.unique(training_data[column_name])) <= 10) and ("=" not in column_name):
                self._categorical_features.append(column_name)
        #print(self._categorical_features)
        #print([len(np.unique(training_data[column_name])) for column_name in training_data.columns])
        #print([np.unique(training_data[column_name]) for column_name in training_data.columns])
        #assert False
        #print(self._mad)
        #print(np.median(training_data.to_numpy(), axis=0))
        #print(training_data.to_numpy()[:, 0])

    # ***************** METRICS FROM US ***************** #
    # Explanation Length count(importance(x) > thresh)
    def exp_length(self, explanation, threshold=1e-6):
        if explanation is None:
            return -1
        explanation_cutoff = [(feat, imp) for feat, imp in explanation if abs(imp) > threshold]
        return len(explanation_cutoff)

    def mean_absolute_importance_difference(self, X):

        dict_exp = dict()
        for exp in X:
            for feat, imp in exp:
                if feat not in dict_exp:
                    dict_exp[feat] = list()
                dict_exp[feat].append(imp)

        maid_list = list()
        for feat, imp_list in dict_exp.items():
            maid_list.append(np.mean(np.abs(np.array(imp_list) - np.mean(imp_list))))

        return np.mean(maid_list)

    # **************** METRICS FROM BARBE *************** #
    # Local-Fidelity sum(dist(X,Xt)*(f(Xt) = g(Xt)))/sum(dist(X,Xt))
    def local_fidelity(self, x, training_data):
        return -1

    # Hit-Rate sum(f(X) = g(X))/|D|
    def hit_rate(self, x, explainer):
        bb_prediction = self._bbmodel.predict(x)[0]
        exp_prediction = explainer.predict(x)[0]
        if exp_prediction is None:
            return -1
        return int(str(bb_prediction) == str(exp_prediction))

    # *************** METRICS FROM S-LIME *************** #
    # Jaccard-Index sum(0, n, |Intersection(Xa, Xb)| / |Union(Xa, Xb)|) / combs(n, 2)
    def jaccard_index(self, X, to_k):
        if len(X) == 0:
            return -1
        sum_terms = 0
        total_combs = 0
        for i in range(len(X)):
            set_i = set([X[i][l][0] for l in range(min([len(X[i]), to_k]))])
            for j in range(len(X)):
                if i != j:
                    set_j = set([X[j][l][0] for l in range(min([len(X[j]), to_k]))])
                    if len(set_i) > 0 or len(set_j) > 0:
                        #print(i, j)
                        #print(set_i.intersection(set_j))
                        #print(set_i.union(set_j))
                        sum_terms += len(set_i.intersection(set_j)) / len(set_i.union(set_j))
                        total_combs += 1
        if total_combs == 0:
            return -1
        return sum_terms / total_combs

    # Positional Jaccard-Index sum(0, n, |Intersection(Xa[k], Xb[k])|) / combs(n, 2)
    def position_jaccard_index(self, X, k):
        if len(X) == 0:
            return -1
        sum_terms = 0
        total_combs = 0
        for i in range(len(X)):
            if len(X[i]) > k:
                set_i = set([X[i][k][0]])
                set_i_plus = set() if len(X[i]) <= (k+1) else set([X[i][k+1][0]])
                for j in range(len(X)):
                    if i != j and len(X[j]) > k:
                        set_j = set([X[j][k][0]])
                        set_j_minus = set() if k-1 < 0 else set([X[j][k - 1][0]])
                        check_exact = len(set_i.intersection(set_j)) / len(set_i.union(set_j))
                        check_down = len(set_i.intersection(set_j_minus)) / len(set_i.union(set_j_minus))
                        check_up = len(set_i_plus.intersection(set_j)) / len(set_i_plus.union(set_j))
                        sum_terms += max([check_exact, check_up, check_down])
                        total_combs += 1
        if total_combs == 0:
            return -1

        return sum_terms / total_combs

    # **************** METRICS FROM LORE **************** #
    # TODO: ??? maybe none focuses on coverage of the counterfactual rule and c-hit

    # *************** METRICS FROM OpenXAI ************** #
    def _reformat_importance(self, imp, imp_feats, return_dict=False):
        feat_imp = dict()
        for feat in self._input_feature_names:
            #print(feat)
            #print(imp_feats)
            #print([i for i in range(len(imp_feats)) if feat in imp_feats[i]])
            feat_imp[feat] = np.mean(imp[np.array([i for i in range(len(imp_feats)) if feat in imp_feats[i]])])

        if return_dict:
            return feat_imp

        return sorted([(feat, imp) for feat, imp in feat_imp.items()], key=lambda x: abs(x[1]), reverse=True)

    def _check_model_rf(self, bbmodel):
        try:
            enc_feature_names = bbmodel['pre'].get_feature_names_out()
            importance = self._reformat_importance(bbmodel['clf'].feature_importances_, enc_feature_names)
            importance_std = dict()

            for tree in bbmodel['clf'].estimators_:
                tree_importance = self._reformat_importance(tree.feature_importances_, enc_feature_names, return_dict=True)
                for feat, imp in tree_importance.items():
                    if feat not in importance_std.keys():
                        importance_std[feat] = list()
                    importance_std[feat].append(imp)

            for feat, imp_list in importance_std.items():
                #print('PLACE: ', np.mean(np.abs(imp_list - np.mean(imp_list))))
                #print(imp_list)
                #print(np.mean(imp_list))
                importance_std[feat] = np.mean(np.abs(imp_list - np.mean(imp_list)))

            return importance, importance_std
        except Exception as e:
            return None, str(e)

    def ground_truth_faithfulness(self, all_explanations):
        gt_feat_imp, gt_std_feat_imp = self._check_model_rf(self._bbmodel)
        if gt_feat_imp is None:
            return -1, -1, -1, -1, -1

        # for each average explanation divide the importance by the overall importance for
        #  that explanation
        global_explanation_dict = dict()
        for single_average_explanation in all_explanations:
            total_abs_imp = 0
            for _, imp in single_average_explanation:
                total_abs_imp += abs(imp)

            for feat, imp in single_average_explanation:
                if feat not in global_explanation_dict:
                    global_explanation_dict[feat] = 0
                if total_abs_imp != 0:
                    global_explanation_dict[feat] += abs(imp)/(abs(total_abs_imp)*len(all_explanations))

        global_explanation = sorted([(feat, imp) for feat, imp in global_explanation_dict.items()], key=lambda x: abs(x[1]), reverse=True)

        # then compare the interpretation to the global explanation
        # two comparisons, one is position based (are they the same order)
        jc5 = self.jaccard_index([global_explanation, gt_feat_imp], 5)
        jcg = self.jaccard_index([global_explanation, gt_feat_imp], int(len(gt_feat_imp)//2))
        #  the other is value based (how does the importance compare)
        ordered_top_n_jaccard = [self.position_jaccard_index([global_explanation, gt_feat_imp], i) for i in range(len(global_explanation))]
        #above_jaccard = [self.position_jaccard_index([global_explanation, gt_feat_imp[1:]], i) for i in range(len(global_explanation))]
        #below_jaccard = [self.position_jaccard_index([global_explanation[1:], gt_feat_imp], i) for i in range(len(global_explanation))]
        #t5o = np.mean(ordered_top_n_jaccard[:5])
        oo = np.mean(ordered_top_n_jaccard)

        rc_ordered_feats = list()
        exp_rc_ordered_feats = list()
        for feat, imp in gt_feat_imp:
            rc_ordered_feats.append(imp)
            if feat in global_explanation_dict:
                exp_rc_ordered_feats.append(global_explanation_dict[feat])
            else:
                exp_rc_ordered_feats.append(0)

        #print(global_explanation)
        #print(gt_feat_imp)
        #print("RC: ", rc_ordered_feats)
        #print("EXP: ", exp_rc_ordered_feats)
        rank_correlation, _ = pearsonr(rc_ordered_feats, exp_rc_ordered_feats)

        explanation_average_mase = 0
        imp_feats = len(gt_feat_imp)
        for feat, imp in gt_feat_imp:
            if gt_std_feat_imp[feat] != 0:
                if feat in global_explanation_dict.keys():
                    # abs global explanation since rf does not have negative importance
                    explanation_average_mase += abs(imp - abs(global_explanation_dict[feat])) / gt_std_feat_imp[feat]
                else:
                    explanation_average_mase += abs(imp) / gt_std_feat_imp[feat]
            else:
                imp_feats -= 1

        if imp_feats != 0:
            explanation_average_mase /= imp_feats
        else:
            explanation_average_mase = -1

        return jc5, jcg, oo, rank_correlation, explanation_average_mase
