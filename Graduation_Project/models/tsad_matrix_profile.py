import numpy as np
import stumpy
from core.base import BaseModel

class TSADMatrixProfile(BaseModel):
    def __init__(self, window_size=50):
        self.window_size = window_size

    def fit(self, X_train: np.ndarray, y_train: np.ndarray = None):
        # Matrix Profile 是严格的距离计算方法
        return self

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        # stumpy 需要 1D 数组
        ts_data = X_test.flatten().astype(float)
        
        # 如果序列长度小于窗口，直接返回全 0 异常得分
        if len(ts_data) <= self.window_size:
            return np.zeros(len(ts_data))
            
        # 计算 Matrix Profile
        mp = stumpy.stump(ts_data, m=self.window_size)
        
        # mp[:, 0] 是距离值，距离越大越异常。
        # pad_width 用于将得分长度与原始 X_test 长度对齐
        pad_length = len(ts_data) - len(mp)
        anomaly_scores = np.pad(mp[:, 0], (0, pad_length), mode='edge')
        
        return anomaly_scores