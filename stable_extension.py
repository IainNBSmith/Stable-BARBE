'''
This script contains code that extends barbe to use counterfactuals.
The extensions add a method to BARBE for requesting k-counterfactuals and
 an object that handles most of the backend requirements.

TODO: implement all three (3) perturbation variants
    1) Balanced: balance the perturbed data. (SMOTE or over-sample)
    2) Cluster: cluster the data with a balanced clustering algorithm.
    3) Cluster-Balanced: cluster the data then generate and balance classes in data.

TODO: To test all of these we get: 3*3 = 9 variant combinations to test (holy moly)

TODO: study the impacts of the number of perturbations (on best variant ideally...)
    1) 100 (2)
    2) 250 (6)
    3) 500 (3)
    4) 750 (7)
    5) 1000 (1)
    6) 2500 (5)
    7) 5000 (4)

'''
import os
import sys

from sklearn.metrics import adjusted_rand_score
import barbe.explainer
import numpy as np
import pandas as pd
import re
from collections import defaultdict
from barbe.explainer import BARBE
from barbe.perturber import BarbePerturber
from imblearn.over_sampling import SMOTE
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans

# TODO: add to reqs
from mixture_models import mixt
from autograd.scipy.special import gammaln


class HiddenPrint:
    def __enter__(self):
        self._original_stdout = sys.stdout
        sys.stdout = open(os.devnull, 'w')

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout.close()
        sys.stdout = self._original_stdout


class MixtWrapper:

    def __init__(self, **kwargs):
        self._init_params_kwargs = kwargs
        self._model = None
        self._params = None

    def get_mean(self, k):
        #print("CHECK: ", self._params.keys())
        return self._params['means'][k]

    def get_cov(self, k):
        sqrt_cov = self._params['sqrt_covs'][k]
        #print("SQRT COV: ", k, self._params['sqrt_covs'][k])
        return np.square(sqrt_cov)

    def fit(self, X, y=None):
        X = X.to_numpy()
        self._model = mixt.TMM(X)
        init_params = self._model.init_params(use_kmeans=True, **self._init_params_kwargs)
        self._params = self._model.fit(init_params, "rms_prop")[-1]

        return self.predict(X)

    def predict(self, X):
        return self._model.labels(X, self._params)

    def predict_proba(self, X):
        cluster_lls = []
        for log_proportion, mean, cov_sqrt, dof in zip(*self._model.unpack_params(self._params)):
            D = len(mean)
            logpdf = (
                    gammaln((dof + D) / 2)
                    - gammaln(dof / 2)
                    - 0.5 * np.log(np.linalg.det(np.pi * dof * cov_sqrt.T @ cov_sqrt))
                    - 0.5
                    * (dof + D)
                    * np.log(
                1
                + np.sum(((X - mean) @ np.linalg.inv(cov_sqrt)) ** 2, axis=1)
                / dof
            )
            )
            cluster_lls.append(log_proportion + logpdf)
        return np.array(cluster_lls) / np.sum(np.array(cluster_lls), axis=0)


class ContaminatedMixtures:
    __doc__ = '''
    '''

    def __init__(self, weight_function=None):
        self._sigma = None
        self._alpha = None
        self._mu = None
        self._eta = None
        self._w = weight_function if weight_function is not None else \
            lambda x: x
        pass

    def _init_clusters(self, X, y):
        # call kmeans for initialization
        pass

    def _phi(self, X):
        p = X.shape[1]
        return ((2*np.pi)**(-p/2)) * (np.linalg.det(self._sigma)**(-1/2)) * np.exp((-1/2)*(X - self._mu).T.dot(np.linalg.inv(self._sigma)).dot(X - self._mu))

    def _likelyhood(self, X, pi, z, v):
        return np.log(np.prod(np.prod(pi * ((self._alpha * self._phi(X))**(v)) * (((1-self._alpha)*self._phi(X))**(1-v)))**(z), axis=0), axis=0)

    def _e_step(self, X, z, v):
        # calculate the expected values of z and v
        z = None
        v = None
        return z, v

    def _cm_step_1(self, X, z, v):
        # calculate pi, alpha, mu, Sigma,
        pi = np.sum(z, axis=0) / z.shape[0]
        self._alpha = np.sum(z * v, axis=0) / np.sum(z, axis=0)
        self._mu = np.sum(z * (v + ((1-v)/self._eta)) * X, axis=0) / np.sum(z * (v + ((1-v)/self._eta)), axis=0)
        self._sigma = (1/np.sum(z, axis=0)) * np.sum(z * (v + ((1-v)/self._eta)) * (X - self._mu).dot((X - self._mu).T))

        C = None  # (1/n) * np.sum(t * (X - self._mu), axis=0)
        q = None  # [U, 0]  update in this step
        a = None  # W^(1/2).dot(C).dot(W^(1/2))
        b = None  # trace(a) - np.sum(a[:d], axis=0)

    def _cm_step_2(self):
        # maximize the likelyhood using eta
        self._eta = None
        return None

    def fit(self, X, y):
        pi = None
        z = None
        v = None
        pass


class ClassBalancedKmeans:
    __doc__ = '''
    In this version of kmeans we choose clusters based on distance and then we select the members of a
     cluster based on their needs to balance the groups.
     
    E-Step:
        An equal number of points in the class label are near a middle point.
    M-Step:
        Reselect the centers based on the values in the group.
    '''

    def __init__(self, k=1, primary_label=None,
                 max_iterations=100, distance_function=None, center_function=None,
                 scale_function=None, n_inits=1, tol=1e-12, scaling_tol=1, mode='hierarchical',
                 **kwargs):
        self._k = k
        self._centers = None
        self._max_iterations = max_iterations
        self._n_inits = n_inits
        self._tol = tol
        self._scaling_tol = scaling_tol
        self._primary_label = primary_label
        self._scale = None
        self._mode = mode

        self._distance_function = self._builtin_distance if distance_function is None else distance_function
        self._scale_function = self._builtin_scale if scale_function is None else scale_function
        self._center_function = self._builtin_center if center_function is None else center_function
        self._initial_balance = 0
        pass

    def _builtin_scale(self, X):
        return np.std(X, axis=0)

    def _builtin_center(self, X, pi):
        max_positions = np.argmax(pi, axis=0)
        new_centers = self._centers.copy()
        #print(max_positions)
        for i in range(self._k):
            new_centers[i] = np.mean(X[max_positions == i, :], axis=0)

        return new_centers

    def _builtin_distance(self, X, mu):
        if len(X.shape) > 1:
            return np.sum(np.abs(X - mu)/(1 + self._scale), axis=1)  # just regular
        return np.sum(np.abs(X - mu)/(1 + self._scale))

    def _loss(self, pi, X, y):
        max_positions = np.argmax(pi, axis=0)
        cumulative_loss = 0
        for i in range(self._k):
            point_distances = self._distance_function(X, self._centers[i])
            #print(f"LOSS ({i}): ", pi[i, :])
            #print(point_distances)
            cumulative_loss += (np.abs(np.sum(point_distances * pi[i, :] * (max_positions == i) * y)/(np.sum(max_positions == i) + 1e-6)) +
                                np.sum(point_distances * pi[i, :] * (max_positions != i))/(np.sum(max_positions != i) + 1e-6))

        return cumulative_loss

    def _e_step(self, tau, X, y):
        # find the distance of each point to each center
        # || v_i - x_i || / sigma
        pi = list()
        distance_sum = 0
        for i in range(self._k):
            distances = self._distance_function(X, self._centers[i])
            #calculate a second distance that punishes distance based on balance
            # || v_i - x_i || / sigma + k (w * ca)

            w = np.mean(np.multiply(y, distances))
            if tau is None:
                tau = np.multiply(distances, 0)

            distances /= (1 + np.abs(w + tau))
            distance_sum += distances
            pi.append(distances)

        for i in range(self._k):
            pi[i] /= distance_sum
            pi[i] = 1 - pi[i]

        return np.array(pi)

    def _m_step(self, tau, pi, X, y):
        # use the groups that are assigned to calculate the centers (mu) again
        self._centers = self._center_function(X, pi)
        # adjust the weights of the assigned points based on their position
        # tau represents the group affinity that a point y has (affinity for negative or positive)
        all_w = 1
        adj_tau = 0
        for i in range(self._k):
            w = np.mean(y * self._distance_function(X, self._centers[i]))  # w = y *
            all_w += (0.5 - w)
            adj_tau += pi[i, :] / abs(0.5 - w)  # [0, 1] = pi *

        if tau is None:
            tau = np.multiply(self._distance_function(X, self._centers[0]), 0)

        tau -= (adj_tau * all_w) / 2
        return tau

    def _hierarchical_clusters(self, X, y, poi_pos=0):
        clusters = np.array([None for _ in range(X.shape[0])])

        n_runs = 0
        #centers_balance = [0 for _ in range(self._k)]
        avg_point_distances = list()

        while n_runs < 2:  # 2 runs. 1 calibrates the centers the other exploits the calibration
            first_time = False
            centers_count = [1 for _ in range(self._k)]
            centers_balance_count = [1 for _ in range(self._k)]
            centers_balance = [(-1)**(i+2) for i in range(self._k)]
            if n_runs < 1:
                centers_count[0] += 5
            else:
                centers_count = [0.37*X.shape[0] for _ in range(self._k)]

            random_order = np.random.choice([i for i in range(X.shape[0])], replace=False,
                                            size=(X.shape[0],))
            #print(random_order)
            #print(len(np.unique(random_order)))
            #print(X.shape[0])
            #print(y)
            #print(self._primary_label)
            #assert False
            for i in range(X.shape[0]):
                position_item = random_order[i]

                distance_to_centers = [self._distance_function(X[position_item, :], self._centers[j]) for j in range(self._k)]
                # first 37% we assign to balance the group's classes
                point_sign = 1 if y[position_item] == self._primary_label else -1

                best_center = np.argsort(distance_to_centers)
                #print(best_center)
                #print(distance_to_centers)
                avg_point_distances.append(distance_to_centers)

                if i < X.shape[0]*0.37:  # within the first 37% be willing to balance data
                    for j in range(1, self._k):
                        distance_relationship = (np.abs(distance_to_centers[best_center[j]] - distance_to_centers[best_center[0]])/
                                                 max([distance_to_centers[best_center[j]], distance_to_centers[best_center[0]]]))
                        centers_distance = self._distance_function(self._centers[best_center[j]],
                                                                   self._centers[best_center[0]])
                        average_distances = (distance_to_centers[best_center[j]] +
                                             distance_to_centers[best_center[0]]) / 2
                        balance_comparison = (centers_balance[best_center[j]] -
                                              centers_balance[best_center[0]])
                        if (#distance_relationship < 0.1 and  # check that the distance is reasonable
                                centers_distance < average_distances and  # check that the centers are also reasonably close
                                (balance_comparison < 0.1*point_sign or  # check that the new point needs more balance
                                centers_count[best_center[j]]/centers_count[best_center[0]] < 0.2)):  # or needed for count
                            previous_0 = best_center[0]
                            best_center[0] = best_center[j]
                            best_center[j] = previous_0
                #else:
                    #assert False
                    #if first_time:
                        #print("BALANCING ", n_runs)
                        #print(centers_balance)
                        #print(centers_count)
                        #print(self._centers)
                        #centers_inner_distance = list()
                        #for i in range(len(self._centers)):
                        #    for j in range(len(self._centers)):
                        #        centers_inner_distance.append(
                        #            (i, j, self._distance_function(self._centers[i], self._centers[j])))
                        #print(centers_inner_distance)
                        #first_time = False

                #print(best_center[0])
                #print(best_center)
                clusters[position_item] = best_center[0]

                if i < X.shape[0] * 0.37:
                    self._centers[best_center[0]] = self._centers[best_center[0]] * centers_count[best_center[0]] + X[i, :]
                    self._centers[best_center[0]] /= (centers_count[best_center[0]] + 1)

                #print(f'RUN: {n_runs} {position_item} {point_sign} {y[position_item]}')
                #print(f'CENTER START: {centers_balance[best_center[0]]} {centers_balance_count[best_center[0]]}')
                #centers_balance[best_center[0]] = (centers_balance[best_center[0]] *
                #                                   centers_balance_count[best_center[0]]) + point_sign

                #centers_balance[best_center[0]] = np.mean(((y[clusters == best_center[0]] == self._primary_label).astype(int))) - 1

                centers_balance[best_center[0]] = 2*(np.mean((y == self._primary_label)[random_order[:(i+1)]][(clusters == best_center[0])[random_order[:(i+1)]]]) - 0.5)

                centers_count[best_center[0]] += 1

                #centers_balance_count[best_center[0]] += 1
                #centers_balance[best_center[0]] /= centers_balance_count[best_center[0]]
                #print(f'CENTER END: {centers_balance[best_center[0]]} {centers_balance_count[best_center[0]]}')

            for i in range(self._k):
                centers_balance[i] = 2*(np.mean((y == self._primary_label)[clusters == i]) - 0.5)

            n_runs += 1

        #assert False
        if False:
            print("END BALANCING ", n_runs)
            print(centers_balance)
            print(centers_count)
            print(self._centers)
            centers_inner_distance = list()
            for i in range(len(self._centers)):
                for j in range(len(self._centers)):
                    centers_inner_distance.append((i, j, self._distance_function(self._centers[i], self._centers[j])))
            print(centers_inner_distance)
            print(avg_point_distances)
        #assert False

        #print("CLUSTER POI is IN: ", int(clusters[poi_pos]))
        return clusters, centers_balance[int(clusters[poi_pos])], centers_count[int(clusters[poi_pos])]/(X.shape[0]+self._k)

    def fit(self, X, y, return_clusters=True):
        local_X = X.copy()
        local_y = y.copy()
        self._scale = self._scale_function(local_X)
        # consider the first point in the array to be an important one to start a center
        self._primary_label = y[0]
        #print("Primary Label: ", self._primary_label)

        if self._mode != 'hierarchical':
            self._centers = [local_X[0, :]]

            # shuffle data and get the next centers
            random_order = np.random.choice([i for i in range(local_X.shape[0])], replace=False,
                                            size=(local_X.shape[0],))
            for i in range(1, self._k):
                random_choice = random_order[i] if random_order[i] != 0 else random_order[-1]
                self._centers.append(local_X[random_choice, :])

            local_X = local_X[random_order, :]
            local_y = np.array(local_y[random_order])
            local_y = np.zeros(shape=local_y.shape)

            local_y[(y == self._primary_label)] = 1
            local_y[(y != self._primary_label)] = -1
            self._initial_balance = np.mean(local_y)

            #print(local_y)
            local_y = local_y.astype(float)

            previous_total_distance = 0
            current_total_distance = 1
            n_iters = 0
            tau = None
            pi = None
            prev_pi = None

            while (abs(current_total_distance - previous_total_distance) > self._tol
                   and n_iters < self._max_iterations):
                pi = self._e_step(tau, local_X, local_y)
                tau = self._m_step(tau, pi, local_X, local_y)
                previous_total_distance = current_total_distance
                current_total_distance = self._loss(pi, local_X, local_y)
                #print(f"LOSS ({n_iters}): {current_total_distance}")
                #if prev_pi is not None:
                #    print(f"ARI ({n_iters}): {adjusted_rand_score(np.argmax(pi[:, np.argsort(random_order)], axis=0), np.argmax(prev_pi[:, np.argsort(random_order)], axis=0))}")
                prev_pi = pi.copy()
                n_iters += 1

            if return_clusters and pi is not None:
                return np.argmax(pi[:, np.argsort(random_order)], axis=0)
        else:
            balance = 1
            prop = 1/self._k
            n_tries = 0
            best_clusters = (1, 0, None)
            #original_balance = np.mean(local_y == self._primary_label) - 0.5
            while (np.abs(balance) > 0.05 or abs(prop - 1/self._k) > 0.1) and n_tries < 100:
                local_X = X.copy()
                local_y = y.copy()
                self._centers = [local_X[0, :].copy()]

                # shuffle data and get the next centers
                random_order = np.random.choice([i for i in range(local_X.shape[0])], replace=False,
                                                size=(local_X.shape[0],))
                for i in range(1, self._k):
                    random_choice = random_order[i] if random_order[i] != 0 else random_order[-1]
                    self._centers.append(local_X[random_choice, :])

                poi_pos = int(np.where(random_order == 0)[0])
                #print(random_order)
                #print(poi_pos)
                #print(local_X[0, :])
                local_X = local_X[random_order, :]
                #print(local_X[poi_pos, :])
                #assert False
                local_y = local_y[random_order]
                n_tries += 1
                clusters, balance, prop = self._hierarchical_clusters(local_X, local_y, poi_pos=poi_pos)
                #print("CLUST: ", balance, prop)
                if ((np.abs(balance) - best_clusters[0]) < 0 and
                        ((((abs(abs(prop - 1/self._k) - abs(best_clusters[1] - 1/self._k)) < 0.05) or
                        abs(prop - 1/self._k) < 0.1) and
                        abs(prop - 1/self._k) < 0.2) or (best_clusters[2] is None or
                                                         ((best_clusters[1] < 1/2*self._k and prop > best_clusters[1]) or
                                                          (best_clusters[1] > 2/self._k and prop < best_clusters[1]))))):
                    random_order_reoriented = [i for i in range(len(random_order))]
                    for i in range(len(random_order)):
                        random_order_reoriented[i] = int(np.argwhere(random_order == i)[0])#, random_order[i])

                    #print(list(random_order))
                    #print(random_order_reoriented)
                    #assert False
                    #print("ORDER")
                    #print(clusters)
                    #print(clusters[np.array(random_order_reoriented)])

                    best_clusters = (np.abs(balance),
                                     prop,
                                     clusters[np.array(random_order_reoriented)].copy())

            #print("Chosen Cluster: ", best_clusters[0], best_clusters[1])
            #assert False
            return best_clusters[2]

    def predict(self, X):
        pass


class ClusterBalancedBARBE(BARBE):
    __doc__ = '''
    clustering_algorithm {'Balanced-Clusters',  # use balanced cluster  
                          'Gaussian-Mixtures',  # use mixtures of multivariate distributions    
                          'None' or None  # use nothing (original)
                         }
    balancing_approach {'SMOTE',  # use the SMOTE algorithm
                        'over-sampling',  # use oversampling
                        'None' or None  # use nothing (original)
                        }
    '''

    def __init__(self, clustering_algorithm=None, balancing_approach=None, **kwargs):
        # change the algorithm that will be used...
        perturber_options = {'clustering_algorithm': clustering_algorithm,
                             'balancing_approach': balancing_approach}

        super().__init__(perturber_method=ClusterBalancedPertuber, **kwargs, **perturber_options)

    def _generate_perturbed_tabular(self, input_data, bbmodel=None):
        # calls to set method to perturb the data, based on the mode
        self._perturbed_data = self._perturber.produce_balanced_perturbation(self._n_perturbations,
                                                                             bbmodel,
                                                                             data_row=input_data)


class ClusterBalancedPertuber(BarbePerturber):
    __doc__ = '''
    cluster_algorithm {'Balanced-Clusters',  # use balanced cluster
                       'Gaussian-Mixtures',  # use mixtures of multivariate distributions   
                       'None' or None  # use nothing (original)
                       }
    balance_approach {'SMOTE',  # use the SMOTE algorithm
                      'under-sampling',  # use oversampling
                      'None' or None  # use nothing (original)
                      }
    '''

    def __init__(self, clustering_algorithm=None, balancing_approach=None,
                 clustering_args=None, balancing_args=None, n_classes=2, **kwargs):
        # change the algorithm that will be used...
        super().__init__(**kwargs)
        self._n_classes = n_classes

        if clustering_args is None:
            clustering_args = dict()
        if balancing_args is None:
            balancing_args = dict()
        self._training_data = kwargs['training_data']
        #print("TRAINING DATA: ", self._training_data)
        #print("ENC TRAINING DATA: ", self._encoder.transform(self._training_data))

        self._named_clustering_algorithm = clustering_algorithm
        self._clustering_algorithm = self._get_clustering_algorithm(clustering_algorithm, **clustering_args)

        self._named_balancing_method = balancing_approach
        self._balancing_method = self._get_balancing_method(balancing_approach, **balancing_args)

    def _get_clustering_algorithm(self, named_algorithm, **kwargs):
        if named_algorithm == 'Balanced-Clusters':
            return ClassBalancedKmeans(k=self._n_classes, **kwargs)
        elif named_algorithm == "KMeans":
            return KMeans(n_clusters=self._n_classes, init='random', n_init=10)
        elif named_algorithm == 'Gaussian-Mixtures':
            # make twice as many clusters as classes
            return GaussianMixture(n_components=self._n_classes, covariance_type="full", n_init=10, **kwargs)
        elif 'MixT' in named_algorithm:
            return MixtWrapper(num_components=self._n_classes, scale=1)#, constraint="VVV")
        return None

    def _get_balancing_method(self, named_method, **kwargs):
        if named_method == 'SMOTE':
            return SMOTE(**kwargs)
        elif named_method == 'under-sampling':
            return None
        return None

    def _get_class_counts(self, pert_classes):
        if self._classes is None:
            self._classes = np.unique(pert_classes)

        pert_classes = np.array(pert_classes)
        class_counts = {}
        for c in self._classes:
            class_counts[c] = (np.sum(pert_classes == c) / self._num_perts)
        return class_counts

    def _check_threshold_balance(self, class_counts, balance_tolerance=0.01):
        total_other = 0
        total_current = 0
        for c, proportion in class_counts.items():
            if c == self._current_class:
                total_current = proportion
            else:
                total_other += proportion

        balance_check = lambda x: x >= abs(0.5 - balance_tolerance)
        return balance_check(total_current) and balance_check(total_other)

    def _undersample_balance(self, num_perturbations, bbmodel, data_row=None, max_iterations=10):
        perturbed_data = self.produce_perturbation(num_perturbations, data_row=data_row)
        pert_classes = bbmodel.predict(perturbed_data)
        self._current_class = pert_classes[0]  # first will be input from produce_perturbation
        self._classes = np.unique(pert_classes)
        self._num_perts = num_perturbations
        class_counts = self._get_class_counts(pert_classes)
        self._iterations = 0
        while self._iterations < max_iterations and not self._check_threshold_balance(class_counts):
            new_perturbed = self.produce_perturbation(num_perturbations, data_row=data_row)
            perturbed_data = pd.concat([perturbed_data, new_perturbed], ignore_index=True)
            new_classes = bbmodel.predict(new_perturbed)
            pert_classes = np.append(pert_classes, new_classes)
            class_counts = self._get_class_counts(pert_classes)
            self._iterations += 1
        # error message if max iterations hit?
        perturbed_data = self._undersample_classes(perturbed_data, pert_classes)
        perturbed_data.iloc[0:1] = self._original_value

        return perturbed_data

    def _undersample_classes(self, pert_data, pert_classes):
        selected_rows = np.array([])
        balance_dict = {}

        total_other_classes = np.sum(pert_classes != self._current_class)
        for c in self._classes:
            satisfied_pos = pert_data.index[np.argwhere(pert_classes == c).reshape((1, -1))[0]]
            if c == self._current_class:
                choice_size = int(self._num_perts//2)
            else:
                # keep the proportions within the others the same, just get them to the right amount
                choice_size = int(((self._num_perts/2) * (len(satisfied_pos)/total_other_classes)) // 1)
            # only select as much data as there is in the dataset
            choice_size = choice_size if len(satisfied_pos) >= choice_size else len(satisfied_pos)
            selected_rows = np.append(selected_rows,
                                      np.random.choice(satisfied_pos, size=choice_size, replace=False))
            balance_dict[c] = choice_size

        selected_rows = np.random.choice(selected_rows, size=len(selected_rows), replace=False)
        self._final_balance = balance_dict
        return pert_data.iloc[selected_rows]

    def _balance_data(self, perturbed_data, bbmodel, data_row):
        if self._named_balancing_method == 'SMOTE':
            enc_perturbed_data = self._encoder.transform(perturbed_data)
            perturbed_labels = bbmodel.predict(perturbed_data)

            enc_resampled_data, _ = self._balancing_method.fit_resample(enc_perturbed_data, perturbed_labels)
            perturbed_data = self._encoder.inverse_transform(enc_resampled_data)

        elif self._named_balancing_method == 'under-sampling':
            perturbed_data = self._undersample_balance(perturbed_data.shape[0], bbmodel, data_row=data_row)

        elif self._named_balancing_method != 'None' and self._named_balancing_method is not None:
            print(f"Stable BARBE Warning: No viable balancing method given, "
                  f"user provided {self._named_balancing_method} instead.")

        return perturbed_data

    def _cluster_data(self, data_row, bbmodel):

        enc_training_data = self._encoder.transform(self._training_data)
        enc_row = self._encoder.transform(data_row)

        if self._named_clustering_algorithm == 'Gaussian-Mixtures':
            clusters = self._clustering_algorithm.fit_predict(enc_training_data)
            row_cluster = self._clustering_algorithm.predict(enc_row)

        elif self._named_clustering_algorithm == "KMeans":
            clusters = self._clustering_algorithm.fit_predict(enc_training_data)
            row_cluster = self._clustering_algorithm.predict(enc_row)

        elif self._named_clustering_algorithm == 'Balanced-Clusters':
            training_labels = bbmodel.predict(self._training_data)
            row_label = bbmodel.predict(data_row)
            training_labels = np.append(row_label, training_labels)
            appended_training = np.append(enc_row, enc_training_data.to_numpy(), axis=0)

            clusters = self._clustering_algorithm.fit(appended_training, training_labels)

            # holy moly random ordering causes a massive mess. I do not recommend it...
            row_cluster = clusters[0]
            clusters = clusters[1:]
            #print(row_cluster)
            #print(clusters)
            #from sklearn.metrics import confusion_matrix
            #print(confusion_matrix(training_labels.astype(str), clusters.astype(str)))
            #for c_label in np.unique(clusters):
            #    for t_label in np.unique(training_labels):
            #        count_match = np.sum((training_labels == t_label) & (c_label == clusters))
            #        prop_balance = 2*(np.mean((training_labels == row_label)[c_label == clusters]) - 0.5)
            #        print(f'Cluster: {c_label}, Class: {t_label} | {count_match} | {prop_balance}')
            #assert False
            # check if the row cluster is balanced
        elif 'MixT' in self._named_clustering_algorithm:  # TODO: also try to separate and cluster based on proportions
            with HiddenPrint():
                clusters = self._clustering_algorithm.fit(enc_training_data)
            row_cluster = self._clustering_algorithm.predict(enc_row)
            # get each of these values from the clustering algorithm
            self._means = self._clustering_algorithm.get_mean(row_cluster[0])
            #self._max, self._min = self._calculate_range(enc_training_data)
            self._covariance = self._clustering_algorithm.get_cov(row_cluster[0])
            self._scale = np.diag(self._covariance)**(1/2)

            self._fix_categorical_variance()

        # use only data of the same cluster as the input sample
        cluster_training_data = enc_training_data.loc[clusters == row_cluster]
        return cluster_training_data

    def _set_distribution_metrics(self, enc_training_data):
        # set distribution metrics used by the perturber in the same way as super().__init__
        self._means = self._calculate_means(enc_training_data)
        self._scale = self._calculate_scale(enc_training_data)
        self._max, self._min = self._calculate_range(enc_training_data)
        self._covariance = self._calculate_covariance(enc_training_data)
        self._fix_categorical_variance()

    def produce_perturbation(self, num_perturbations, data_row=None):
        if self._named_clustering_algorithm == 'prop-MixT':
            perturbations = None
            enc_row = self._encoder.transform(data_row)
            proportion = self._clustering_algorithm.predict_proba(enc_row)
            for i in range(self._n_classes):
                # set each value to use for perturbations of each class
                self._means = self._clustering_algorithm.get_mean(i)
                self._covariance = self._clustering_algorithm.get_cov(i)
                self._scale = np.diag(self._covariance) ** (1 / 2)
                #print("PROP: ", i, proportion)
                self._fix_categorical_variance()

                if perturbations is None:
                    perturbations = super().produce_perturbation(int(num_perturbations*proportion[i][0]), data_row=data_row)
                else:
                    new_perts = super().produce_perturbation(int(num_perturbations*proportion[i][0]), data_row=data_row)
                    perturbations = pd.concat([perturbations, new_perts], ignore_index=True)

        return super().produce_perturbation(num_perturbations, data_row=data_row)

    def produce_balanced_perturbation(self, num_perturbations, bbmodel, data_row=None):

        if self._clustering_algorithm is not None:  # cluster if method given
            # learn clusters
            cluster_data = self._cluster_data(data_row, bbmodel)
            if self._named_clustering_algorithm != 'MixT':
                self._set_distribution_metrics(cluster_data)

        # produce perturbations like original BARBE
        perturbed_data = self.produce_perturbation(num_perturbations, data_row=data_row)

        if self._named_balancing_method is not None:  # balance if method given
            perturbed_data = self._balance_data(perturbed_data, bbmodel, data_row)

        # set the first row to the original data
        perturbed_data.iloc[0:1] = self._original_value
        return perturbed_data
