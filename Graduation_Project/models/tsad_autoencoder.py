import numpy as np
from core.base import BaseModel
from pyod.models.auto_encoder import AutoEncoder

class TSADAutoEncoder(BaseModel):
    def __init__(self, epochs=20, contamination=0.05):
        self.model = AutoEncoder(
            hidden_neuron_list=[16, 8, 8, 16], 
            epoch_num=epochs, 
            contamination=contamination,
            verbose=0  # 关闭进度条避免终端输出冗杂
        )

    def fit(self, X_train: np.ndarray, y_train: np.ndarray = None):
        # PyOD 接收 (n_samples, n_features) 格式
        self.model.fit(X_train)
        return self

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        # decision_function 返回所有点的连续异常得分
        return self.model.decision_function(X_test)