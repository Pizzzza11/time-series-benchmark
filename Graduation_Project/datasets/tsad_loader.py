import pandas as pd
import numpy as np
from core.base import BaseDataset

class TSBUADDatasetLoader(BaseDataset):
    def __init__(self, file_path, train_ratio=0.3):
        self.file_path = file_path
        self.train_ratio = train_ratio

    def load(self):
        # 智能兼容.xls,.xlsx,.csv,.out 等各种格式
        if self.file_path.endswith('.xls') or self.file_path.endswith('.xlsx'):
            df = pd.read_excel(self.file_path, header=None)
        else:
            df = pd.read_csv(self.file_path, header=None)
            
        # 【核心修复】：强制将前两列转换为数字。
        # 如果遇到像 "Data", "Label" 这样的表头英文字符串，errors='coerce' 会自动把它们变成空值 (NaN)
        col_x = pd.to_numeric(df.iloc[:, 0], errors='coerce')
        col_y = pd.to_numeric(df.iloc[:, 1], errors='coerce')
        
        # 将这两列重新合并，并使用 dropna() 删掉包含 NaN 的行（这就巧妙地自动去除了表头行）
        clean_data = pd.concat([col_x, col_y], axis=1).dropna().to_numpy()
        
        # 提取特征 X (第一列) 和标签 y (第二列)
        X = clean_data[:, 0].astype(float).reshape(-1, 1)
        y = clean_data[:, 1].astype(int)
        
        # 时序切割：前30%作为历史正常数据训练，后70%用于测试评估
        split_point = int(len(X) * self.train_ratio)
        X_train, y_train = X[:split_point], y[:split_point]
        X_test, y_test = X[split_point:], y[split_point:]
        
        return X_train, X_test, y_train, y_test