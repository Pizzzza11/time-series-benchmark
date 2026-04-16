import abc

class BaseDataset(abc.ABC):
    #数据集的标准接口
    @abc.abstractmethod
    def load(self):
        #所有数据集子类必须实现该方法，且严格返回 X_train, X_test, y_train, y_test
        pass

class BaseModel(abc.ABC):
    #算法模型的标准接口
    @abc.abstractmethod
    def fit(self, X_train, y_train=None):
        #模型训练
        pass

    @abc.abstractmethod
    def predict(self, X_test):
        #模型预测
        pass