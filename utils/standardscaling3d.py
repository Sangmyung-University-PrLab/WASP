from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

class StandardScaler3D(BaseEstimator, TransformerMixin):
    def __init__(self, axis=(0, 2)):
        """
        axis: 평균과 표준편차를 계산할 축. (0,2)를 사용하면, 모든 배치와 시계열을 포함한 채널별 글로벌 통계가 계산됩니다.
        """
        self.axis = axis

    def fit(self, X, y=None):
        # (0,2) 축에 대해 계산하면 shape는 (1, channels, 1)이 됨
        self.mean_ = np.mean(X, axis=self.axis, keepdims=True)
        self.std_ = np.std(X, axis=self.axis, keepdims=True)
        return self

    def transform(self, X, y=None):
        return (X - self.mean_) / self.std_

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X, y)

    def inverse_transform(self, X, y=None):
        return X * self.std_ + self.mean_
