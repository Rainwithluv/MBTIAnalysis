import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os

# =========================
# 0. 配置
# =========================
INPUT_FILE = r"D:\code_VScode\python\MBTI\output\mbti_empath_features.csv"   
OUTPUT_DIR = r"D:\code_VScode\python\MBTI\output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# Matplotlib中文显示配置
# =========================
plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "PingFang SC"]  # 指定支持中文的字体
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示为方块的问题

# =========================
# 1. 读取数据
# =========================
df = pd.read_csv(INPUT_FILE)

meta_cols = ["author", "mbti"]
feature_cols = df.columns.difference(meta_cols)

# =========================
# 2. 按 MBTI 计算均值（核心画像）
# =========================
mbti_mean = df.groupby("mbti")[feature_cols].mean()
mbti_mean.to_csv(f"{OUTPUT_DIR}\mbti_mean.csv")

# =========================
# 3. 每个 MBTI 的代表性特征（Top-K）
# =========================
TOP_K = 15
records = []

for mbti in mbti_mean.index:
    top_feats = (
        mbti_mean.loc[mbti]
        .sort_values(ascending=False)
        .head(TOP_K)
    )
    for feat, val in top_feats.items():
        records.append({
            "mbti": mbti,
            "feature": feat,
            "mean_value": val
        })

top_feature_df = pd.DataFrame(records)
top_feature_df.to_csv(f"{OUTPUT_DIR}/mbti_top_features.csv", index=False)

# =========================
# 4. 差异度分析（跨 MBTI 方差）
# =========================
feature_variance = mbti_mean.var().sort_values(ascending=False)

high_var_df = feature_variance.reset_index()
high_var_df.columns = ["feature", "variance"]
high_var_df.to_csv(f"{OUTPUT_DIR}/mbti_high_variance_features.csv", index=False)

# =========================
# 5. 可视化
# =========================

## 5.1 热力图（最能区分 MBTI 的特征）
TOP_DIFF = 20
top_diff_features = feature_variance.head(TOP_DIFF).index

plt.figure(figsize=(14, 7))
sns.heatmap(
    mbti_mean[top_diff_features],
    cmap="coolwarm",
    linewidths=0.5
)
plt.title("MBTI 心理语言特征差异热力图")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/mbti_heatmap.png", dpi=300)
plt.close()

## 5.2 单一 MBTI 画像条形图（示例：INFP）
TARGET_MBTI = "INFP"

plt.figure(figsize=(8, 6))
mbti_mean.loc[TARGET_MBTI].sort_values(ascending=False).head(15).plot(
    kind="bar"
)
plt.title(f"{TARGET_MBTI} 语言心理特征画像")
plt.ylabel("Normalized Score")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/{TARGET_MBTI}_profile.png", dpi=300)
plt.close()

# =========================
# 6. 映射到 MBTI 四维结构
# =========================

mbti_4d_map = {
    "EI": ["communication", "speaking", "social_media", "friends"],
    "NS": ["philosophy", "magic", "imagination", "art"],
    "TF": ["emotional", "sympathy", "anger", "affection"],
    "JP": ["order", "planning", "achievement", "work"]
}

projection = []

for mbti in mbti_mean.index:
    row = {"mbti": mbti}
    for dim, feats in mbti_4d_map.items():
        valid_feats = [f for f in feats if f in mbti_mean.columns]
        row[dim] = mbti_mean.loc[mbti, valid_feats].mean()
    projection.append(row)

mbti_4d_df = pd.DataFrame(projection)
mbti_4d_df.to_csv(f"{OUTPUT_DIR}/mbti_4d_projection.csv", index=False)

print("✅ 分析完成，所有结果已输出")
