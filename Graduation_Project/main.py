import sys
import os
import pandas as pd
from datetime import datetime

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core.evaluator import Evaluator
from datasets.tsc_loader import UCRDataset
from datasets.tsad_loader import TSBUADDatasetLoader

# TSC 算法导入
from models.tsc_rocket import TSCRocket
from models.tsc_dtw import TSCDTW
from models.tsc_catch22rf import TSCCatch22RF

# TSAD 算法导入
from models.tsad_iforest import TSADIsolationForest
from models.tsad_matrix_profile import TSADMatrixProfile
from models.tsad_autoencoder import TSADAutoEncoder

# 配置
OUTPUT_DIR = "./feature_selection"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 辅助函数
def run_pipeline(task_type, dataset_handler, model_handler):
    """统一的训练-预测-评测流水线"""
    X_train, X_test, y_train, y_test = dataset_handler.load()
    model_handler.fit(X_train, y_train)
    y_pred = model_handler.predict(X_test)
    metrics = Evaluator.evaluate(task_type, y_test, y_pred)
    return metrics

def log_info(msg):
    print(f"[INFO] {msg}")

def log_success(msg):
    print(f"[SUCCESS] {msg}")

def log_error(msg):
    print(f"[ERROR] {msg}")

# 主程序
def main():
    log_info(f"时序数据分析统一测试框架启动，时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    all_results = []
    
    # TSC 任务
    tsc_datasets = [
        "ArrowHead", "Herring", "Plane", "FaceFour",
        "Beef", "Coffee", "OliveOil",
        "ECG200", "MedicalImages",
        "Chinatown", "GunPoint", "Trace",
        "SyntheticControl", "TwoPatterns", "CBF"
    ]
    
    tsc_models = {
        "1NN-DTW": TSCDTW(n_neighbors=1),
        "Catch22-RF": TSCCatch22RF(n_estimators=100, random_state=42),
        "ROCKET": TSCRocket(random_state=42)
    }
    
    tsc_total = len(tsc_datasets) * len(tsc_models)
    log_info(f"TSC 任务: {len(tsc_datasets)} 数据集 × {len(tsc_models)} 算法 = {tsc_total} 个实验")
    
    tsc_counter = 0
    for ds_name in tsc_datasets:
        for model_name, model in tsc_models.items():
            tsc_counter += 1
            print(f"[{tsc_counter}/{tsc_total}] TSC | {ds_name} | {model_name}")
            try:
                data = UCRDataset(dataset_name=ds_name)
                metrics = run_pipeline("TSC", data, model)
                acc = metrics.get("Accuracy")
                f1 = metrics.get("Macro-F1")
                all_results.append({
                    "Task": "TSC",
                    "Dataset": ds_name,
                    "Algorithm": model_name,
                    "Accuracy": acc,
                    "Macro-F1": f1,
                    "AUC-ROC": None,
                    "AUC-PR": None,
                    "Status": "Success"
                })
                log_success(f"Accuracy={acc:.4f}, Macro-F1={f1:.4f}")
            except Exception as e:
                log_error(f"失败: {str(e)[:80]}")
                all_results.append({
                    "Task": "TSC",
                    "Dataset": ds_name,
                    "Algorithm": model_name,
                    "Accuracy": None,
                    "Macro-F1": None,
                    "AUC-ROC": None,
                    "AUC-PR": None,
                    "Status": f"Failed: {str(e)[:50]}"
                })
    
    # TSAD 任务
    tsad_files = [
        "YAHOO_WebService.csv", "NAB_WebService.csv", "IOPS_WebService.csv",
        "MSL_Sensor.csv", "SMAP_Sensor.csv", "Exathlon_Facility.csv", "SMD_Facility.csv",
        "MITDB_Medical.csv", "SVDB_Medical.csv",
        "Daphnet_HumanActivity.csv", "NAB_Traffic.csv", "TAO_Environment.csv",
        "Stock_Finance.csv", "MGAB_Synthetic.csv", "TODS_Synthetic.csv"
    ]
    
    tsad_models = {
        "IsolationForest": TSADIsolationForest(contamination='auto', random_state=42),
        "MatrixProfile": TSADMatrixProfile(window_size=50),
        "AutoEncoder": TSADAutoEncoder(epochs=20)
    }
    
    tsad_total = len(tsad_files) * len(tsad_models)
    log_info(f"TSAD 任务: {len(tsad_files)} 文件 × {len(tsad_models)} 算法 = {tsad_total} 个实验")
    
    tsad_counter = 0
    for file_name in tsad_files:
        file_path = os.path.join("data", file_name)
        if not os.path.exists(file_path):
            log_error(f"文件不存在，跳过: {file_path}")
            for model_name in tsad_models.keys():
                tsad_counter += 1
                print(f"[{tsad_counter}/{tsad_total}] TSAD | {file_name} | {model_name}")
                all_results.append({
                    "Task": "TSAD",
                    "Dataset": file_name,
                    "Algorithm": model_name,
                    "Accuracy": None,
                    "Macro-F1": None,
                    "AUC-ROC": None,
                    "AUC-PR": None,
                    "Status": "Skipped: File not found"
                })
            continue
        
        # 数据加载（一次，供所有算法使用）
        try:
            tsad_data = TSBUADDatasetLoader(file_path=file_path, train_ratio=0.3)
        except Exception as e:
            log_error(f"数据加载失败 {file_name}: {str(e)[:80]}")
            for model_name in tsad_models.keys():
                tsad_counter += 1
                print(f"[{tsad_counter}/{tsad_total}] TSAD | {file_name} | {model_name}")
                all_results.append({
                    "Task": "TSAD",
                    "Dataset": file_name,
                    "Algorithm": model_name,
                    "Accuracy": None,
                    "Macro-F1": None,
                    "AUC-ROC": None,
                    "AUC-PR": None,
                    "Status": f"Failed: Data load error"
                })
            continue
        
        for model_name, model in tsad_models.items():
            tsad_counter += 1
            print(f"[{tsad_counter}/{tsad_total}] TSAD | {file_name} | {model_name}")
            try:
                metrics = run_pipeline("TSAD", tsad_data, model)
                roc = metrics.get("AUC-ROC")
                pr = metrics.get("AUC-PR")
                all_results.append({
                    "Task": "TSAD",
                    "Dataset": file_name,
                    "Algorithm": model_name,
                    "Accuracy": None,
                    "Macro-F1": None,
                    "AUC-ROC": roc,
                    "AUC-PR": pr,
                    "Status": "Success"
                })
                log_success(f"AUC-ROC={roc:.4f}, AUC-PR={pr:.4f}")
            except Exception as e:
                log_error(f"失败: {str(e)[:80]}")
                all_results.append({
                    "Task": "TSAD",
                    "Dataset": file_name,
                    "Algorithm": model_name,
                    "Accuracy": None,
                    "Macro-F1": None,
                    "AUC-ROC": None,
                    "AUC-PR": None,
                    "Status": f"Failed: {str(e)[:50]}"
                })
    
    # 保存结果
    results_df = pd.DataFrame(all_results)
    column_order = ["Task", "Dataset", "Algorithm", "Status", 
                    "Accuracy", "Macro-F1", "AUC-ROC", "AUC-PR"]
    results_df = results_df[[c for c in column_order if c in results_df.columns]]
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(OUTPUT_DIR, f"experiment_results_{timestamp}.csv")
    results_df.to_csv(output_file, index=False)
    log_success(f"实验结果已保存至: {output_file}")
    
    # 统计
    success_cnt = results_df[results_df["Status"] == "Success"].shape[0]
    total_cnt = len(results_df)
    log_info(f"实验统计: 成功 {success_cnt}/{total_cnt}")
    
    # 打印各任务平均性能
    for task in ["TSC", "TSAD"]:
        task_df = results_df[results_df["Task"] == task]
        if task_df.empty:
            continue
        valid = task_df[task_df["Status"] == "Success"]
        if task == "TSC" and not valid.empty:
            avg_acc = valid.groupby("Algorithm")["Accuracy"].mean().round(4)
            avg_f1 = valid.groupby("Algorithm")["Macro-F1"].mean().round(4)
            log_info(f"TSC 平均 Accuracy:\n{avg_acc.to_string()}")
            log_info(f"TSC 平均 Macro-F1:\n{avg_f1.to_string()}")
        elif task == "TSAD" and not valid.empty:
            avg_roc = valid.groupby("Algorithm")["AUC-ROC"].mean().round(4)
            avg_pr = valid.groupby("Algorithm")["AUC-PR"].mean().round(4)
            log_info(f"TSAD 平均 AUC-ROC:\n{avg_roc.to_string()}")
            log_info(f"TSAD 平均 AUC-PR:\n{avg_pr.to_string()}")
    
    log_info(f"全部完成，结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()