from core.base import BaseModel
from aeon.classification.convolution_based import RocketClassifier

class TSCRocket(BaseModel):
    #ROCKET 算法：通过随机卷积核提取特征，速度极快且准确率高
    def __init__(self, random_state=42):
        self.model = RocketClassifier(random_state=random_state)
    
    def fit(self, X_train, y_train=None):
        print(f"        [ROCKET] 训练中...")
        self.model.fit(X_train, y_train)
    
    def predict(self, X_test):
        return self.model.predict(X_test)