import os
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis, entropy
from aeon.datasets import load_classification
from sktime.transformations.panel.catch22 import Catch22

# 导入 TSAD 数据加载器
from datasets.tsad_loader import TSBUADDatasetLoader

# 配置

TSC_DATASETS = [
    "ArrowHead", "Herring", "Plane", "FaceFour",
    "Beef", "Coffee", "OliveOil",
    "ECG200", "MedicalImages",
    "Chinatown", "GunPoint", "Trace",
    "SyntheticControl", "TwoPatterns", "CBF",
]

TSAD_FILES = list(set([
    "YAHOO_WebService.csv", "NAB_WebService.csv", "IOPS_WebService.csv",
    "MSL_Sensor.csv", "SMAP_Sensor.csv", "Exathlon_Facility.csv", "SMD_Facility.csv",
    "MITDB_Medical.csv", "SVDB_Medical.csv",
    "Daphnet_HumanActivity.csv", "NAB_Traffic.csv", "TAO_Environment.csv",
    "Stock_Finance.csv", "MGAB_Synthetic.csv", "TODS_Synthetic.csv",
]))

# 需要保留的特征
BASE_FEATURES = ['Length', 'Instances', 'Mean', 'Std', 'Skewness', 'Kurtosis']
SELECTED_CATCH22 = [
    'C22_CO_FirstMin_ac',                # 自相关第一最小值
    'C22_CO_trev_1_num',                 # 时间反转不对称性
    'C22_FC_LocalSimple_mean1_taures'    # 局部简单均值
]
TSC_SPECIFIC = ['Num_Classes', 'Class_Entropy', 'Class_Imbalance']
TSAD_SPECIFIC = ['Anomaly_Ratio', 'Anomaly_AvgSize', 'Anomaly_Clusters', 'Anomaly_MaxSize']

# Catch22 全部名称
CATCH22_NAMES = [
    "C22_DN_HistogramMode_5", "C22_DN_HistogramMode_10", "C22_DN_OutlierInclude",
    "C22_DN_OutlierInclude_abs", "C22_DN_Mean", "C22_DN_Spread_Std",
    "C22_CO_Embed2_Dist_tau_d_expfit", "C22_CO_Embed2_Basic_tau_std",
    "C22_CO_FirstMin_ac", "C22_CO_FirstZero_ac",
    "C22_CO_HistogramModeEven_2_5", "C22_CO_HistogramModeEven_2_10",
    "C22_CO_HistogramModeEven_3_5", "C22_CO_HistogramModeEven_3_10",
    "C22_CO_trev_1_num", "C22_CO_trev_1_sd",
    "C22_FC_LocalSimple_mean1_taures", "C22_FC_LocalSimple_mean3_taures",
    "C22_IN_AutoMutualInfoStats_40", "C22_IN_AutoMutualInfoStats_40_f",
    "C22_SB_BinaryStats_diff_long", "C22_SB_BinaryStats_mean_long"
]
#提取三个特征值
def extract_catch22_selected(X_3d: np.ndarray):

    transformer = Catch22()
    catch22_df = transformer.fit_transform(X_3d)
    features = {}
    for i, col in enumerate(catch22_df.columns):
        if i < len(CATCH22_NAMES):
            name = CATCH22_NAMES[i]
            if name in SELECTED_CATCH22:
                features[name] = round(catch22_df[col].mean(), 4)
    return features
#提取基础统计特征
def extract_base_stats(X_3d: np.ndarray):

    flattened = X_3d.flatten()
    return {
        "Length": X_3d.shape[2],
        "Instances": X_3d.shape[0],
        "Mean": round(np.mean(flattened), 4),
        "Std": round(np.std(flattened), 4),
        "Skewness": round(skew(flattened), 4),
        "Kurtosis": round(kurtosis(flattened), 4),
    }
#标签转整数
def convert_labels_to_int(y):

    if hasattr(y, 'values'):
        y = y.values
    try:
        if y.dtype.kind in ['U', 'S']:
            unique_labels = np.unique(y)
            label_to_int = {label: i for i, label in enumerate(unique_labels)}
            y_int = np.array([label_to_int[label] for label in y])
            return y_int, len(unique_labels)
        else:
            y_int = y.astype(np.int64)
            return y_int, len(np.unique(y_int))
    except Exception:
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y_int = le.fit_transform(y)
        return y_int, len(le.classes_)

# 主程序

def main():
    tsc_records = []
    tsad_records = []

    # TSC 数据集处理
    print(">>> 处理 TSC 数据集")
    for ds_name in TSC_DATASETS:
        try:
            print(f"  -> {ds_name}")
            X, y = load_classification(ds_name)
            if not isinstance(X, np.ndarray):
                X = np.array(X)
            X = X.astype(np.float64)
            if X.ndim == 2:
                X = X.reshape(X.shape[0], 1, X.shape[1])

            # 提取特征
            record = {"Task": "TSC", "Dataset": ds_name}
            record.update(extract_base_stats(X))
            record.update(extract_catch22_selected(X))

            # 分类专属特征
            y_int, num_classes = convert_labels_to_int(y)
            record["Num_Classes"] = num_classes
            class_counts = np.bincount(y_int)
            if len(class_counts) > 1 and np.min(class_counts) > 0:
                imbalance_ratio = np.max(class_counts) / np.min(class_counts)
            else:
                imbalance_ratio = 1.0
            record["Class_Imbalance"] = round(imbalance_ratio, 4)
            record["Class_Entropy"] = round(entropy(class_counts / len(y_int)), 4)

            tsc_records.append(record)
            print(f"      实例数={X.shape[0]}, 长度={X.shape[2]}, 类别数={num_classes}")
        except Exception as e:
            print(f"      失败: {e}")

    # TSAD 数据集处理 
    print("\n>>> 处理 TSAD 数据集")
    for file_name in TSAD_FILES:
        file_path = os.path.join("data", file_name)
        if not os.path.exists(file_path):
            print(f"  [!] 文件不存在: {file_name}")
            continue
        try:
            print(f"  -> {file_name}")
            import warnings
            warnings.filterwarnings('ignore', category=pd.errors.DtypeWarning)

            loader = TSBUADDatasetLoader(file_path=file_path, train_ratio=0.3)
            X_train, X_test, y_train, y_test = loader.load()
            X_full = np.vstack([X_train, X_test])
            y_full = np.concatenate([y_train, y_test])

            # 整条序列视为一个样本
            X_full_3d = X_full.flatten().reshape(1, 1, -1).astype(np.float64)
            record = {"Task": "TSAD", "Dataset": file_name.replace('.csv', '')}
            record.update(extract_base_stats(X_full_3d))
            record.update(extract_catch22_selected(X_full_3d))

            # 异常检测专属特征
            record["Anomaly_Ratio"] = round(np.sum(y_full) / len(y_full), 6)
            anomaly_pos = np.where(y_full == 1)[0]
            if len(anomaly_pos) > 0:
                gaps = np.diff(anomaly_pos)
                clusters = np.split(anomaly_pos, np.where(gaps > 1)[0] + 1)
                cluster_lens = [len(c) for c in clusters]
                record["Anomaly_Clusters"] = len(cluster_lens)
                record["Anomaly_AvgSize"] = round(np.mean(cluster_lens), 2)
                record["Anomaly_MaxSize"] = int(np.max(cluster_lens))
            else:
                record["Anomaly_Clusters"] = 0
                record["Anomaly_AvgSize"] = 0
                record["Anomaly_MaxSize"] = 0

            tsad_records.append(record)
            print(f"      长度={len(y_full)}, 异常比例={record['Anomaly_Ratio']:.4f}")
        except Exception as e:
            print(f"      失败: {e}")

    # 保存结果
    os.makedirs("./feature_selection", exist_ok=True)

    if tsc_records:
        df_tsc = pd.DataFrame(tsc_records)
        # 调整列顺序
        cols_tsc = ['Task', 'Dataset'] + BASE_FEATURES + TSC_SPECIFIC + SELECTED_CATCH22
        cols_tsc = [c for c in cols_tsc if c in df_tsc.columns]
        df_tsc = df_tsc[cols_tsc]
        df_tsc.to_csv("./feature_selection/TSC_simplified_features.csv", index=False)
        print(f"\n✓ TSC 简化特征已保存: ./feature_selection/TSC_simplified_features.csv")
        print(f"  记录数: {len(df_tsc)}, 特征数: {len(df_tsc.columns)}")

    if tsad_records:
        df_tsad = pd.DataFrame(tsad_records)
        cols_tsad = ['Task', 'Dataset'] + BASE_FEATURES + TSAD_SPECIFIC + SELECTED_CATCH22
        cols_tsad = [c for c in cols_tsad if c in df_tsad.columns]
        df_tsad = df_tsad[cols_tsad]
        df_tsad.to_csv("./feature_selection/TSAD_simplified_features.csv", index=False)
        print(f"\n✓ TSAD 简化特征已保存: ./feature_selection/TSAD_simplified_features.csv")
        print(f"  记录数: {len(df_tsad)}, 特征数: {len(df_tsad.columns)}")

    print("\n特征提取与简化完成！")

if __name__ == "__main__":
    main()