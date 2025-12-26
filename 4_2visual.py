import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# ==========================
# 配置参数
# ==========================
# 输入CSV文件路径（替换为你的数据文件路径）
INPUT_FILE = r"D:\code_VScode\python\MBTI\output\mbti_key_feature_ranks.csv"
# 输出目录（保存可视化图表）
OUTPUT_DIR = r"D:\code_VScode\python\MBTI\output\visualization"
# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 中文显示配置
plt.rcParams["font.family"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "PingFang SC"]
plt.rcParams["axes.unicode_minus"] = False

# ==========================
# 1. 读取CSV数据
# ==========================
# 读取数据（确保CSV列名是：feature, rank, mbti）
df = pd.read_csv(INPUT_FILE)

# 数据校验：检查必要列是否存在
required_cols = ["feature", "rank", "mbti"]
if not all(col in df.columns for col in required_cols):
    raise ValueError(f"CSV文件必须包含列：{required_cols}")

# 数据透视：行=MBTI，列=feature，值=rank（用于热力图和雷达图）
pivot_df = df.pivot(index="mbti", columns="feature", values="rank")

# ==========================
# 可视化1：单特征排名条形图（可指定特征，也可批量生成）
# ==========================
def plot_single_feature_rank(feature_name):
    """绘制单个特征的MBTI排名条形图"""
    # 筛选该特征的数据并按排名排序
    feature_data = df[df["feature"] == feature_name].sort_values("rank")
    # 绘制条形图
    plt.figure(figsize=(12, 6))
    sns.barplot(x="mbti", y="rank", data=feature_data, palette="viridis")
    plt.title(f"{feature_name} 特征的MBTI排名", fontsize=14, fontweight="bold")
    plt.xlabel("MBTI类型", fontsize=12)
    plt.ylabel("排名（数值越小越靠前）", fontsize=12)
    plt.xticks(rotation=45)
    plt.grid(axis="y", alpha=0.3)
    # 保存图片
    output_path = os.path.join(OUTPUT_DIR, f"{feature_name}_rank.png")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"单特征排名图已保存：{output_path}")

# 示例：绘制指定特征的排名图（可替换为你的特征名，如friends、positive_emotion等）
target_features = ["friends", "swearing_terms", "love", "weapon"]
for feat in target_features:
    if feat in df["feature"].unique():
        plot_single_feature_rank(feat)
    else:
        print(f"警告：特征{feat}不存在于数据中，跳过绘制")

# 可选：批量生成所有特征的单特征排名图
# for feat in df["feature"].unique():
#     plot_single_feature_rank(feat)

# ==========================
# 可视化2：所有特征的MBTI排名热力图
# ==========================
plt.figure(figsize=(14, 10))
# 热力图：颜色越红排名越高（数值大），越蓝排名越低（数值小）
sns.heatmap(pivot_df, cmap="RdYlBu_r", annot=True, fmt="d", linewidths=0.5, cbar_kws={"label": "排名"})
plt.title("各MBTI在不同特征上的排名热力图", fontsize=16, fontweight="bold")
plt.xlabel("特征", fontsize=12)
plt.ylabel("MBTI类型", fontsize=12)
plt.xticks(rotation=45)
# 保存图片
output_path = os.path.join(OUTPUT_DIR, "mbti_feature_rank_heatmap.png")
plt.tight_layout()
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"热力图已保存：{output_path}")

# ==========================
# 可视化3：MBTI综合排名雷达图（可指定MBTI，也可批量生成）
# ==========================
def plot_mbti_radar(mbti_name):
    """绘制单个MBTI的特征排名雷达图"""
    if mbti_name not in pivot_df.index:
        print(f"警告：MBTI{mbti_name}不存在于数据中，跳过绘制")
        return
    # 获取该MBTI的所有特征排名
    mbti_data = pivot_df.loc[mbti_name].reset_index()
    mbti_data.columns = ["feature", "rank"]
    # 排名反转：将排名1（最好）转为最高值，排名16（最差）转为最低值（雷达图更直观）
    mbti_data["rank_reversed"] = 17 - mbti_data["rank"]  # 若排名不是1-16，可改为：max_rank + 1 - mbti_data["rank"]

    # 雷达图的角度设置
    features = mbti_data["feature"].tolist()
    values = mbti_data["rank_reversed"].tolist()
    angles = np.linspace(0, 2 * np.pi, len(features), endpoint=False).tolist()
    # 闭合雷达图
    values += values[:1]
    angles += angles[:1]
    features += features[:1]

    # 绘制雷达图
    fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(polar=True))
    ax.plot(angles, values, "o-", linewidth=2, label=mbti_name)
    ax.fill(angles, values, alpha=0.25)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(features[:-1], fontsize=10)
    # 调整y轴刻度（根据实际排名范围调整）
    max_reversed = mbti_data["rank_reversed"].max()
    ax.set_yticks(np.arange(1, max_reversed + 1, 2))
    ax.set_yticklabels(np.arange(1, max_reversed + 1, 2), fontsize=8)
    ax.set_title(f"{mbti_name} 特征排名雷达图（数值越高排名越靠前）", fontsize=14, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.2, 1.0))
    # 保存图片
    output_path = os.path.join(OUTPUT_DIR, f"{mbti_name}_rank_radar.png")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"雷达图已保存：{output_path}")

# 示例：绘制指定MBTI的雷达图（可替换为你的MBTI名，如ESFJ、ESTJ、INFP等）
target_mbtis = ["ESFJ", "ESTJ", "INFP", "ISTP"]
for mbti in target_mbtis:
    plot_mbti_radar(mbti)

# 可选：批量生成所有MBTI的雷达图
# for mbti in pivot_df.index:
#     plot_mbti_radar(mbti)

# ==========================
# 可视化4：特征排名分组柱状图（前3和后3 MBTI对比）
# ==========================
def plot_feature_group_bar(feature_name):
    """绘制单个特征的前3和后3 MBTI排名对比柱状图"""
    if feature_name not in df["feature"].unique():
        print(f"警告：特征{feature_name}不存在于数据中，跳过绘制")
        return
    # 筛选该特征的数据并按排名排序
    feature_data = df[df["feature"] == feature_name].sort_values("rank")
    # 取前3名和后3名
    top3 = feature_data.head(3)
    bottom3 = feature_data.tail(3)
    combined_data = pd.concat([top3, bottom3])

    # 绘制柱状图
    plt.figure(figsize=(10, 6))
    sns.barplot(x="mbti", y="rank", hue="mbti", data=combined_data, palette="Set1", legend=False)
    plt.title(f"{feature_name} 特征排名前3与后3 MBTI对比", fontsize=14, fontweight="bold")
    plt.xlabel("MBTI类型", fontsize=12)
    plt.ylabel("排名（数值越小越靠前）", fontsize=12)
    plt.grid(axis="y", alpha=0.3)
    # 标注排名数值
    for i, row in enumerate(combined_data.itertuples()):
        plt.text(i, row.rank + 0.2, str(row.rank), ha="center", fontsize=10)
    # 保存图片
    output_path = os.path.join(OUTPUT_DIR, f"{feature_name}_top3_bottom3.png")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"分组柱状图已保存：{output_path}")

# 示例：绘制指定特征的分组柱状图
for feat in ["love", "weapon", "party"]:
    plot_feature_group_bar(feat)

print("\n所有可视化图表生成完成！")