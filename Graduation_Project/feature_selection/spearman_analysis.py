import os
import pandas as pd
import numpy as np
from scipy.stats import spearmanr

# ==================== 获取脚本所在目录 ====================
script_dir = os.path.dirname(os.path.abspath(__file__))

# ==================== 读取文件 ====================
results = pd.read_csv(os.path.join(script_dir, 'experiment_results_20260403_160515.csv'))
tsc_feat = pd.read_csv(os.path.join(script_dir, 'TSC_simplified_features.csv'))
tsad_feat = pd.read_csv(os.path.join(script_dir, 'TSAD_simplified_features.csv'))

print("文件加载成功！")
print(f"结果文件行数: {len(results)}")
print(f"TSC特征行数: {len(tsc_feat)}")
print(f"TSAD特征行数: {len(tsad_feat)}")

# ==================== 修复：统一数据集名称格式 ====================
# 对于 TSAD 任务，去掉结果表中的 .csv 后缀
results['Dataset_clean'] = results['Dataset']
tsad_mask = results['Task'] == 'TSAD'
results.loc[tsad_mask, 'Dataset_clean'] = results.loc[tsad_mask, 'Dataset'].str.replace('.csv', '', regex=False)

print("\n修复后的数据集名称示例（TSAD）:")
print(results[tsad_mask][['Dataset', 'Dataset_clean']].drop_duplicates().head())

# ==================== 辅助函数 ====================
def compute_spearman_for_task(task_name, results_df, feature_df, perf_metric):
    """
    task_name: 'TSC' 或 'TSAD'
    results_df: 包含 Task, Dataset_clean, Algorithm, 性能列
    feature_df: 特征表，包含 Dataset 和数值特征
    perf_metric: 要分析的性能指标，如 'Accuracy' 或 'AUC-ROC'
    返回: DataFrame (Feature, Algorithm, rho, p_value, N)
    """
    # 筛选该任务的结果
    task_results = results_df[results_df['Task'] == task_name].copy()
    
    # 获取所有算法
    algorithms = task_results['Algorithm'].unique()
    
    # 特征列（排除非数值列）
    exclude = ['Dataset', 'Task']
    feature_cols = [c for c in feature_df.columns if c not in exclude and feature_df[c].dtype != 'object']
    
    # 获取共同数据集
    common_datasets = set(feature_df['Dataset']) & set(task_results['Dataset_clean'])
    
    print(f"\n{task_name} 任务:")
    print(f"  特征表数据集数: {len(feature_df)}")
    print(f"  结果表数据集数: {len(task_results['Dataset_clean'].unique())}")
    print(f"  共同数据集数: {len(common_datasets)}")
    if len(common_datasets) > 0:
        print(f"  共同数据集示例: {list(common_datasets)[:5]}")
    print(f"  特征数量: {len(feature_cols)}")
    print(f"  算法列表: {list(algorithms)}")
    
    records = []
    for algo in algorithms:
        # 提取该算法在每个数据集上的性能
        algo_perf = task_results[task_results['Algorithm'] == algo].set_index('Dataset_clean')[perf_metric]
        
        # 合并特征
        merged = feature_df.set_index('Dataset').join(algo_perf, how='inner')
        print(f"  {algo} - {perf_metric}: 合并后数据集数 {len(merged)}")
        
        if len(merged) < 3:
            print(f"    警告: 共同数据集少于3个，跳过")
            continue
        
        for feat in feature_cols:
            # 去掉缺失值
            valid = merged[[feat, perf_metric]].dropna()
            if len(valid) < 3:
                continue
            rho, p = spearmanr(valid[feat], valid[perf_metric])
            records.append({
                'Task': task_name,
                'Feature': feat,
                'Algorithm': algo,
                'Metric': perf_metric,
                'Spearman_rho': round(rho, 4),
                'p_value': round(p, 6),
                'N': len(valid)
            })
    
    print(f"  生成记录数: {len(records)}")
    return pd.DataFrame(records)

# ==================== 计算 TSC ====================
print("\n" + "="*50)
print("开始计算 TSC 任务相关性...")
print("="*50)

# TSC 的数据集名称本来就没有后缀，直接使用原始 Dataset 列
results_tsc = results[results['Task'] == 'TSC'].copy()
results_tsc['Dataset_clean'] = results_tsc['Dataset']

tsc_spearman_acc = compute_spearman_for_task('TSC', 
                                               pd.concat([results_tsc, results[results['Task']=='TSAD']], ignore_index=True), 
                                               tsc_feat, 'Accuracy')
tsc_spearman_f1 = compute_spearman_for_task('TSC', 
                                              pd.concat([results_tsc, results[results['Task']=='TSAD']], ignore_index=True), 
                                              tsc_feat, 'Macro-F1')

if len(tsc_spearman_acc) > 0 or len(tsc_spearman_f1) > 0:
    tsc_spearman = pd.concat([tsc_spearman_acc, tsc_spearman_f1], ignore_index=True)
else:
    tsc_spearman = pd.DataFrame()

# ==================== 计算 TSAD ====================
print("\n" + "="*50)
print("开始计算 TSAD 任务相关性...")
print("="*50)

# 使用修复后的 Dataset_clean
results_tsad = results[results['Task'] == 'TSAD'].copy()

tsad_spearman_roc = compute_spearman_for_task('TSAD', results_tsad, tsad_feat, 'AUC-ROC')
tsad_spearman_pr = compute_spearman_for_task('TSAD', results_tsad, tsad_feat, 'AUC-PR')

if len(tsad_spearman_roc) > 0 or len(tsad_spearman_pr) > 0:
    tsad_spearman = pd.concat([tsad_spearman_roc, tsad_spearman_pr], ignore_index=True)
else:
    tsad_spearman = pd.DataFrame()

# ==================== 保存结果 ====================
output_dir = script_dir
tsc_output = os.path.join(output_dir, 'spearman_tsc.csv')
tsad_output = os.path.join(output_dir, 'spearman_tsad.csv')

if len(tsc_spearman) > 0:
    tsc_spearman.to_csv(tsc_output, index=False, float_format='%.4f')
    print(f"\nTSC 相关性记录数: {len(tsc_spearman)}")
    print(f"  保存至: {tsc_output}")
else:
    print(f"\nTSC 无有效记录")

if len(tsad_spearman) > 0:
    tsad_spearman.to_csv(tsad_output, index=False, float_format='%.4f')
    print(f"TSAD 相关性记录数: {len(tsad_spearman)}")
    print(f"  保存至: {tsad_output}")
else:
    print(f"TSAD 无有效记录")

# ==================== 显示高相关性结果预览 ====================
print("\n" + "="*50)
print("高相关性结果预览 (|ρ| > 0.6 且 p < 0.05):")
print("="*50)

for df, name in [(tsc_spearman, 'TSC'), (tsad_spearman, 'TSAD')]:
    if len(df) > 0 and 'Spearman_rho' in df.columns:
        high_corr = df[(abs(df['Spearman_rho']) > 0.6) & (df['p_value'] < 0.05)]
        if len(high_corr) > 0:
            print(f"\n{name}:")
            print(high_corr[['Feature', 'Algorithm', 'Metric', 'Spearman_rho', 'p_value', 'N']].to_string(index=False))
        else:
            print(f"\n{name}: 无高相关性记录")
    else:
        print(f"\n{name}: 无有效数据")

# ==================== 可选：显示所有相关系数（便于查看） ====================
print("\n" + "="*50)
print("TSAD 所有相关系数（按绝对值排序）:")
print("="*50)
if len(tsad_spearman) > 0:
    tsad_sorted = tsad_spearman.sort_values('Spearman_rho', key=abs, ascending=False)
    print(tsad_sorted[['Feature', 'Algorithm', 'Metric', 'Spearman_rho', 'p_value', 'N']].head(20).to_string(index=False))
else:
    print("TSAD 数据为空，请检查数据集名称匹配问题")