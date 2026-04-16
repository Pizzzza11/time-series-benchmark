import numpy as np
from core.base import BaseModel
from sktime.transformations.panel.catch22 import Catch22
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline

class TSCCatch22RF(BaseModel):
    def __init__(self, n_estimators=100, random_state=42):
        # 构建流水线：提取22个数学特征 -> 随机森林分类
        self.model = make_pipeline(
            Catch22(),
            RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray = None):
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        return self.model.predict(X_test)