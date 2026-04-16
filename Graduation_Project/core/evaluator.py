from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, average_precision_score

class Evaluator:
    @staticmethod
    def evaluate(task_type, y_true, y_pred):
        if task_type == "TSC":
            # TSC任务：分类准确率和宏平均F1
            acc = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred, average='macro')
            return {"Accuracy": round(acc, 4), "Macro-F1": round(f1, 4)}
            
        elif task_type == "TSAD":
            # TSAD任务：计算无阈值偏置的 AUC-ROC 和 AUC-PR (average_precision_score)
            auc_roc = roc_auc_score(y_true, y_pred)
            auc_pr = average_precision_score(y_true, y_pred)
            return {"AUC-ROC": round(auc_roc, 4), "AUC-PR": round(auc_pr, 4)}
            
        else:
            raise ValueError("不支持的任务类型")