from core.base import BaseDataset
from aeon.datasets import load_classification

class UCRDataset(BaseDataset):
    def __init__(self, dataset_name):
        self.dataset_name = dataset_name

    def load(self):
        print(f"    [数据层] 正在加载 UCR 数据集: {self.dataset_name}...")
        X_train, y_train = load_classification(name=self.dataset_name, split="train")
        X_test, y_test = load_classification(name=self.dataset_name, split="test")
        
        print(f"    原始形状 - 训练集: {X_train.shape}, 测试集: {X_test.shape}")
        
        # 统一转换为标准3D格式: (n_samples, n_channels, n_timepoints)
        X_train = self._to_3d(X_train)
        X_test = self._to_3d(X_test)
        
        print(f"    标准化后 - 训练集: {X_train.shape}, 测试集: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test
    
    def _to_3d(self, X):
        #统一转换为 (n_samples, n_channels, n_timepoints) 格式
        if len(X.shape) == 2:
            # 2D: (n_samples, n_timepoints) -> 添加通道维度
            return X.reshape(X.shape[0], 1, X.shape[1])
        elif len(X.shape) == 3:
            # 3D: 确保格式为 (n_samples, n_channels, n_timepoints)
            # aeon 返回的是 (n_samples, n_timepoints, n_channels)
            if X.shape[2] < X.shape[1]:  # channels < timepoints，说明顺序不对
                return X.transpose(0, 2, 1)
            return X
        else:
            raise ValueError(f"不支持的数据维度: {X.shape}")