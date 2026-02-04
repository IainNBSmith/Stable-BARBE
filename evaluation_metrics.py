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

    def relative_input_stability(self, X, k, X_pert, epsilon=1e-6):
        # for each explanation compare each value
        #np.linalg.norm(x, ord=2)
        X_dict = list()
        for i in range(len(X)):
            Xi_dict = dict()
            for k in range(len(X[i])):
                Xi_dict[X[i][k][0]] = X[i][k][1]
            X_dict.append(Xi_dict)
        max_ris = None
        for i in range(len(X)):
            for j in range(len(X)):
                if i != j:
                    operators = set(X_dict[i].keys()).union(set(X_dict[j].keys()))
                    ei = np.array([X_dict[i][ops] if ops in X_dict[i] else 0 for ops in operators])
                    ej = np.array([X_dict[j][ops] if ops in X_dict[j] else 0 for ops in operators])
                    xi = self._encoder.transform(X_pert.iloc[i:(i+1)]).to_numpy()[0, :]
                    xj = self._encoder.transform(X_pert.iloc[j:(j+1)]).to_numpy()[0, :]
                    # Add epsilon for categorical values which may always be set to zero, this assumes no natural -1 values
                    ris = np.linalg.norm((ei - ej)/(epsilon+ei), ord=2) / np.nanmax([np.linalg.norm((xi - xj)/(epsilon+xi), ord=2), epsilon])
                    #print("RIS CALC: ", ei, ej, xi, xj, ris)
                    if max_ris is None or ris > max_ris:
                        max_ris = ris
        if max_ris is None:
            return -1
        return np.log(max_ris)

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

    def sum_of_scaled_distance(self, x, xc, wanted_class):
        enc_start = self._encoder.transform(x).to_numpy().reshape((-1, 1)).flatten()
        enc_end = self._encoder.transform(xc).to_numpy().reshape((-1, 1)).flatten()
        #print("ENC START: ", enc_start)
        enc_end = np.nan_to_num(enc_end)
        #print("ENC END: ", enc_end)
        return np.nansum(np.abs(enc_start - enc_end) / self._std)


class CounterfactualMetrics:
    def __init__(self, training_data, bbmodel):
        # probability density function, standard deviations, function to make all features numeric
        self._bbmodel = bbmodel
        self._encoder = CategoricalEncoder()
        training_data = self._encoder.fit_transform(training_data)
        self._means = np.mean(training_data.to_numpy(), axis=0)
        self._cov = np.cov(training_data.T)
        self._std = np.std(training_data)

        self._mad = median_abs_deviation(training_data.to_numpy(), axis=0)

        self._categorical_features = self._encoder.get_categorical_features()
        for i in range(len(training_data.columns)):
            column_name = training_data.columns[i]
            if len(np.unique(training_data[column_name])) <= 10 or self._mad[i] <= 1e-16:
                self._categorical_features.append(column_name)
        # print(self._categorical_features)
        # print([len(np.unique(training_data[column_name])) for column_name in training_data.columns])
        # print([np.unique(training_data[column_name]) for column_name in training_data.columns])
        # assert False
        # print(self._mad)
        # print(np.median(training_data.to_numpy(), axis=0))
        # print(training_data.to_numpy()[:, 0])

    # ***************** METRICS FROM US ***************** #
    # Density-Ratio pdf(X)/pdf(Xc)
    def density_ratio(self, x, xc, wanted_class):
        enc_start = self._encoder.transform(x)
        enc_end = self._encoder.transform(xc)
        # print(enc_start)
        # print(enc_end)
        # print(self._means)
        # print(self._cov)
        enc_end = np.nan_to_num(enc_end)
        cdf_start = multivariate_normal.pdf(np.nan_to_num(enc_start), self._means, self._cov, allow_singular=True)
        cdf_end = multivariate_normal.pdf(np.nan_to_num(enc_end), self._means, self._cov, allow_singular=True)
        return np.log10(cdf_start / cdf_end)

    # Sum-of-Scaled-Distances sum((X-Xc)/sigma)
    def sum_of_scaled_distance(self, x, xc, wanted_class):
        enc_start = self._encoder.transform(x).to_numpy()[0]
        enc_end = self._encoder.transform(xc).to_numpy()[0]
        # print(enc_start)
        enc_end = np.nan_to_num(enc_end)
        # print(enc_end)
        return np.nansum(np.abs(enc_start - enc_end) / self._std)

    # N-Counterfactual-Hits sum(f(Xc) =/= f(X))
    def n_counter_hits(self, x, xc, wanted_class):
        return -1

    # **************** METRICS FROM BARBE *************** #
    # Local-Fidelity sum(dist(X,Xt)*(f(Xt) = g(Xt)))/sum(dist(X,Xt))
    def local_fidelity(self, x, training_data):
        return -1

    # Hit-Rate sum(f(X) = g(X))/|D|
    def hit_rate(self, x, explainer):
        bb_prediction = self._bbmodel.predict(x)[0]
        # print(x)
        exp_prediction = explainer.predict(x.to_dict('records'))[0]
        if exp_prediction is None:
            return -1
        return int(str(bb_prediction) == str(exp_prediction))

    # **************** METRICS FROM DiCE **************** #
    # %Valid-CF/Counterfactual Hit-Rate sum(f(Xc) =/= f(X))/|D|
    def counter_hit_rate(self, x, xc, wanted_class):
        return int(str(self._bbmodel.predict(xc)[0]) == str(wanted_class))

    def _continuous_distance(self, x, xc):
        encoded_x = self._encoder.transform(x).to_numpy()[0]
        encoded_xc = self._encoder.transform(xc).to_numpy()[0]
        cat_inds = self._encoder.get_categorical_indices()
        col_names = self._encoder.transform(x).columns

        total_cont_inds = 0
        sum_measure = 0

        for i in range(len(encoded_x)):
            if i not in cat_inds and col_names[i] not in self._categorical_features:
                sum_measure += np.abs(encoded_x[i] - encoded_xc[i]) / self._mad[i]
                total_cont_inds += 1

        if total_cont_inds == 0:
            return -1

        return sum_measure / total_cont_inds

    def _categorical_distance(self, x, xc):
        cat_feats = self._categorical_features
        sum_measure = 0
        n_cat = 0
        for col_name in x.columns:
            if col_name in self._categorical_features:
                sum_measure += int(x[col_name].values[0] != xc[col_name].values[0])
                n_cat += 1
        if n_cat == 0:
            return -1
        return sum_measure / len(cat_feats)

    # Continuous-Proximity sum(dist_cont(Xc, X))/k
    def continuous_proximity(self, x, xc, wanted_class):
        return self._continuous_distance(x, xc)

    # Categorical-Proximity sum(dist_cat(Xc, X))/k
    def categorical_proximity(self, x, xc, wanted_class):
        return self._categorical_distance(x, xc)

    # TODO: figure out why categorical is not working properly
    # Diversity sum(sum(dist(Xci, Xcj)))/combinations(k, 2)
    def cpp_diversity_continuous(self, Xc):
        ctf_matrix = np.zeros(shape=(len(Xc), len(Xc)))
        for i in range(len(Xc)):
            for j in range(len(Xc)):
                continuous_distance = self._continuous_distance(Xc[i], Xc[j])
                if continuous_distance == -1:
                    return -1
                ctf_matrix[i, j] = 1 / (1 + continuous_distance)

                if i == j:
                    ctf_matrix[i, j] += numpy.random.uniform(low=-1e-8, high=1e-8)

        return np.linalg.det(ctf_matrix)

    def cpp_diversity_categorical(self, Xc):
        cat_feats = self._categorical_features
        if len(cat_feats) == 0:
            return -1
        ctf_matrix = np.zeros(shape=(len(Xc), len(Xc)))
        for i in range(len(Xc)):
            for j in range(len(Xc)):
                ctf_matrix[i, j] = 1 / (1 + self._categorical_distance(Xc[i], Xc[j]))
                if i == j:
                    ctf_matrix[i, j] += numpy.random.uniform(low=-1e-8, high=1e-8)
        return np.linalg.det(ctf_matrix)

    def diversity_continuous(self, Xc):
        total_dist = 0
        total_cf_combs = 0

        for i in range(len(Xc)):
            for j in range(i + 1, len(Xc)):
                cont_distance = self._continuous_distance(Xc[i], Xc[j])
                if cont_distance == -1:
                    return -1

                total_dist += cont_distance
                total_cf_combs += 1

        if total_cf_combs == 0:
            return -1

        return total_dist / total_cf_combs

    def cpp_diversity_our_metric(self, Xc):
        cat_feats = self._categorical_features
        ctf_matrix = np.zeros(shape=(len(Xc), len(Xc)))
        for i in range(len(Xc)):
            for j in range(len(Xc)):
                ctf_matrix[i, j] = 1 / (1 + (self.sum_of_scaled_distance(Xc[i], Xc[j], None) / len(Xc[i])))
                if i == j:
                    ctf_matrix[i, j] += numpy.random.uniform(low=-1e-8, high=1e-8)
        return np.linalg.det(ctf_matrix)

    def diversity_our_metric(self, Xc):
        total_dist = 0
        total_cf_combs = 0
        for i in range(len(Xc)):
            for j in range(i + 1, len(Xc)):
                total_dist += self.sum_of_scaled_distance(Xc[i], Xc[j], None) / len(Xc[i])
                total_cf_combs += 1
        if total_cf_combs == 0:
            return -1
        return total_dist / total_cf_combs

    def diversity_categorical(self, Xc):
        cat_feats = self._categorical_features
        if len(cat_feats) == 0:
            return -1
        total_dist = 0
        total_cf_combs = 0
        for i in range(len(Xc)):
            for j in range(i + 1, len(Xc)):
                total_dist += self._categorical_distance(Xc[i], Xc[j])
                total_cf_combs += 1

        if total_cf_combs == 0:
            return -1
        return total_dist / total_cf_combs

    # **************** METRICS FROM EECE **************** #
    # TODO: ??? maybe none focuses mostly on timing and strange distance metrics

    # **************** METRICS FROM LORE **************** #
    # TODO: ??? maybe none focuses on coverage of the counterfactual rule and c-hit

