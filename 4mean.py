import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cosine, euclidean
from itertools import combinations

# ==========================
# 1. 数据加载与预处理
# ==========================
# 请替换为你的数据文件路径（支持csv/xlsx，根据实际格式选择读取方式）
file_path = r"D:\code_VScode\python\MBTI\output\mbti_mean.csv"

# =========================
# Matplotlib中文显示配置
# =========================
plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "PingFang SC"]  # 指定支持中文的字体
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示为方块的问题


# 读取数据（如果是xlsx，将pd.read_csv改为pd.read_excel）
df = pd.read_csv(file_path)

# 检查数据形状（应是17行？注意：你提到行名是16种MBTI，需确认是否有多余行并删除）
print(f"原始数据形状：{df.shape}")

# 处理可能的多余行（例如：如果最后一行是总计/空行，删除）
# 保留行名为16种MBTI的行（可根据实际情况调整筛选条件）
mbti_types = [
    "ESTP", "ESTJ", "ESFP", "ENTJ", "ENFP", "INFP",
    "ENTP", "INFJ", "ISTJ", "INTJ", "INTP", "ISFJ",
    "ENFJ", "ESFJ", "ISTP", "ISFP"
]
df = df[df["mbti"].isin(mbti_types)].reset_index(drop=True)
print(f"处理后数据形状：{df.shape}")  # 应输出(16, 195)

# 分离元数据和特征数据
meta_col = "mbti"
feature_cols = [col for col in df.columns if col != meta_col]
# 将mbti设为索引，方便后续操作
df_features = df.set_index(meta_col)[feature_cols]

# ==========================
# 2. 计算每个人格Top10得分最高的特征
# ==========================
def get_top_features(df, top_n=10):
    """获取每个MBTI的TopN特征"""
    top_features_dict = {}
    for mbti in df.index:
        # 按得分降序排序，取TopN
        top_feats = df.loc[mbti].sort_values(ascending=False).head(top_n)
        top_features_dict[mbti] = top_feats
    return top_features_dict

# 执行Top10特征提取
top10_features = get_top_features(df_features, top_n=10)

# 输出并保存Top10特征结果
print("\n========== 各MBTI Top10特征 ==========")
top10_list = []
for mbti, feats in top10_features.items():
    print(f"\n{mbti}:")
    print(feats.round(4))  # 保留4位小数
    # 整理为DataFrame格式保存
    for feat, score in feats.items():
        top10_list.append({
            "mbti": mbti,
            "feature": feat,
            "score": round(4)
        })
top10_df = pd.DataFrame(top10_list)
top10_df.to_csv(r"D:\code_VScode\python\MBTI\output\mbti_top10_features.csv", index=False, encoding="utf-8-sig")
print("\nTop10特征已保存至 mbti_top10_features.csv")

# ==========================
# 3. 选取10个关键特征，分析16种类型的得分排序
# ==========================
# 方法：选择所有特征中「方差最大的10个特征」作为关键特征（方差大=区分度高）
feature_variance = df_features.var(axis=0).sort_values(ascending=False)
top10_key_features = feature_variance.head(10).index.tolist()
print(f"\n========== 10个关键特征（方差最大） ==========")
print(top10_key_features)

# 提取关键特征的得分数据
df_key_features = df_features[top10_key_features]

# 对每个关键特征，按得分排序并输出
print("\n========== 各关键特征的MBTI得分排序 ==========")
key_feature_ranks = []
for feat in top10_key_features:
    # 按得分降序排序
    rank = df_key_features[feat].sort_values(ascending=False)
    print(f"\n特征「{feat}」得分排序：")
    print(rank.round(4))
    # 整理排序结果
    for idx, (mbti, score) in enumerate(rank.items(), 1):
        key_feature_ranks.append({
            "feature": feat,
            "rank": idx,
            "mbti": mbti,
            "score": round(4)
        })
# 保存关键特征排序结果
key_rank_df = pd.DataFrame(key_feature_ranks)
key_rank_df.to_csv(r"D:\code_VScode\python\MBTI\output\mbti_key_feature_ranks.csv", index=False, encoding="utf-8-sig")
print("\n关键特征排序结果已保存至 mbti_key_feature_ranks.csv")

# 可视化：10个关键特征的MBTI得分（热力图）
plt.figure(figsize=(12, 8))
import seaborn as sns
sns.heatmap(df_key_features, cmap="coolwarm", annot=False, linewidths=0.5, fmt=".2f")
plt.title("16种MBTI在10个关键特征上的得分热力图", fontsize=12)
plt.xlabel("关键特征", fontsize=10)
plt.ylabel("MBTI类型", fontsize=10)
plt.tight_layout()
plt.savefig(r"D:\code_VScode\python\MBTI\output\mbti_key_features_heatmap.png", dpi=300, bbox_inches="tight")
plt.close()

# ==========================
# 4. 计算任意两种MBTI的特征向量相似度（余弦相似度+欧氏距离）
# ==========================
def calculate_mbti_similarity(df, metric="cosine"):
    """
    计算MBTI间的相似度
    metric: "cosine"（余弦相似度，越接近1越相似）或 "euclidean"（欧氏距离，值越小越相似）
    """
    mbti_list = df.index.tolist()
    similarity_results = []
    # 生成所有两两组合（不重复）
    for (mbti1, mbti2) in combinations(mbti_list, 2):
        vec1 = df.loc[mbti1].values
        vec2 = df.loc[mbti2].values
        if metric == "cosine":
            # 余弦相似度：1 - 余弦距离
            similarity = 1 - cosine(vec1, vec2)
            metric_name = "cosine_similarity"
        elif metric == "euclidean":
            # 欧氏距离（可归一化，这里直接计算原始值）
            similarity = euclidean(vec1, vec2)
            metric_name = "euclidean_distance"
        else:
            raise ValueError("metric仅支持cosine或euclidean")
        similarity_results.append({
            "mbti1": mbti1,
            "mbti2": mbti2,
            metric_name: round(4)
        })
    return pd.DataFrame(similarity_results)

# 计算余弦相似度
cosine_sim_df = calculate_mbti_similarity(df_features, metric="cosine")
cosine_sim_df.to_csv(r"D:\code_VScode\python\MBTI\output\mbti_cosine_similarity.csv", index=False, encoding="utf-8-sig")
print("\n余弦相似度结果已保存至 mbti_cosine_similarity.csv")

# 计算欧氏距离
euclidean_dist_df = calculate_mbti_similarity(df_features, metric="euclidean")
euclidean_dist_df.to_csv(r"D:\code_VScode\python\MBTI\output\mbti_euclidean_distance.csv", index=False, encoding="utf-8-sig")
print("欧氏距离结果已保存至 mbti_euclidean_distance.csv")

# 输出最相似和最不相似的MBTI（余弦相似度）
print("\n========== 余弦相似度Top10（最相似） ==========")
top10_similar = cosine_sim_df.sort_values("cosine_similarity", ascending=False).head(10)
print(top10_similar)

print("\n========== 余弦相似度Bottom10（最不相似） ==========")
bottom10_similar = cosine_sim_df.sort_values("cosine_similarity", ascending=True).head(10)
print(bottom10_similar)

# 可视化：MBTI相似度矩阵（余弦相似度）
# 构建相似度矩阵
mbti_list = df_features.index.tolist()
sim_matrix = np.eye(len(mbti_list))  # 对角线为1（自身相似）
# 填充相似度值
for idx1, mbti1 in enumerate(mbti_list):
    for idx2, mbti2 in enumerate(mbti_list):
        if idx1 < idx2:
            # 从cosine_sim_df中查找对应值
            row = cosine_sim_df[
                ((cosine_sim_df["mbti1"] == mbti1) & (cosine_sim_df["mbti2"] == mbti2)) |
                ((cosine_sim_df["mbti1"] == mbti2) & (cosine_sim_df["mbti2"] == mbti1))
            ]
            sim = row["cosine_similarity"].values[0]
            sim_matrix[idx1, idx2] = sim
            sim_matrix[idx2, idx1] = sim
# 转换为DataFrame
sim_matrix_df = pd.DataFrame(sim_matrix, index=mbti_list, columns=mbti_list)

# 绘制相似度矩阵热力图
plt.figure(figsize=(14, 12))
sns.heatmap(sim_matrix_df, cmap="Blues", annot=True, fmt=".2f", linewidths=0.5)
plt.title("MBTI特征向量余弦相似度矩阵", fontsize=14)
plt.tight_layout()
plt.savefig(r"D:\code_VScode\python\MBTI\output\mbti_similarity_matrix.png", dpi=300, bbox_inches="tight")
plt.close()

print("\n所有分析完成，结果文件已保存！")