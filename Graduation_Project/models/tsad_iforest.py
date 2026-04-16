import numpy as np
from core.base import BaseModel
from sklearn.ensemble import IsolationForest

class TSADIsolationForest(BaseModel):
    # 真实情况中 contamination (异常率) 应根据具体数据集特性调整
    def __init__(self, contamination=0.02, random_state=42):
        self.model = IsolationForest(contamination=contamination, random_state=random_state)
        
    def fit(self, X_train, y_train=None):
        self.model.fit(X_train)
        
    def predict(self, X_test):
        preds = self.model.predict(X_test)
        return np.array([1 if p == -1 else 0 for p in preds])