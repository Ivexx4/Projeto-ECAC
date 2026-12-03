"""Compatibility definition required to load the fitted Section 14 pipeline."""

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA


class AdaptivePCAPre(TransformerMixin, BaseEstimator):
    """Keep the fitted PCA pre-reduction used before the final LDA stage."""

    def __init__(self, max_dims=30, random_state=42):
        self.max_dims = max_dims
        self.random_state = random_state
        self.pca_ = None

    def fit(self, X, y=None):
        n_features = X.shape[1]
        n_components = min(self.max_dims, n_features - 1)
        if n_components > 0:
            self.pca_ = PCA(n_components=n_components, random_state=self.random_state)
            self.pca_.fit(X)
        return self

    def transform(self, X):
        if self.pca_ is not None:
            return self.pca_.transform(X)
        return X
