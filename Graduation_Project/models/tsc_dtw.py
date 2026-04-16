import numpy as np
from core.base import BaseModel
from sktime.classification.distance_based import KNeighborsTimeSeriesClassifier

class TSCDTW(BaseModel):
    def __init__(self, n_neighbors=1):
        # 使用动态时间规整(DTW)作为距离度量的最近邻分类器
        self.model = KNeighborsTimeSeriesClassifier(distance="dtw", n_neighbors=n_neighbors)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray = None):
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        return self.model.predict(X_test)