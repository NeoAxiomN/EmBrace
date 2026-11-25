# methods/embrace/selector/PARC.py

import numpy as np
import scipy.stats
import sklearn.preprocessing


class PARCEvaluator:
    def __init__(self, n_dims=None):
        self.n_dims = n_dims

    def feature_reduce(self, features):
        if self.n_dims is None:
            return features

        from sklearn.decomposition import PCA

        return PCA(n_components=self.n_dims).fit_transform(features)

    @staticmethod
    def get_upper_triangle(rdm):
        return rdm[np.triu_indices(rdm.shape[0], 1)]

    def compute_parc(self, features, labels, num_classes):
        if len(features) < 3 or len(np.unique(labels, axis=0)) < 2:
            return float("nan")

        features = sklearn.preprocessing.StandardScaler().fit_transform(self.feature_reduce(features))
        label_matrix = np.eye(num_classes)[labels] if labels.ndim == 1 else labels

        feature_rdm = 1 - np.corrcoef(features)
        label_rdm = 1 - np.corrcoef(label_matrix)
        correlation, _ = scipy.stats.spearmanr(
            self.get_upper_triangle(feature_rdm), self.get_upper_triangle(label_rdm))

        return float(correlation * 100)
