import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
import os

# ==========================
# 配置参数
# ==========================
# 输入文件路径（包含mbti和feature列，每个mbti有10个关键词）
INPUT_FILE = r"D:\code_VScode\python\MBTI\output\mbti_top10_features.csv"
# 输出目录（保存词云图）
OUTPUT_DIR = r"D:\code_VScode\python\MBTI\output\wordcloud"
# 确保输出目录存在
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 自定义颜色方案（为16种MBTI分配不同的颜色映射，增强区分性）
color_maps = [
    "viridis", "plasma", "inferno", "magma", "cividis",
    "Blues", "Greens", "Reds", "Purples", "Oranges",
    "coolwarm", "seismic", "hsv", "tab10", "tab20", "Set3"
]

# ==========================
# 1. 读取数据
# ==========================
df = pd.read_csv(INPUT_FILE)
# 确保mbti列和feature列存在
if not {"mbti", "feature"}.issubset(df.columns):
    raise ValueError("数据文件必须包含'mbti'和'feature'列")

# 按MBTI分组，提取每个MBTI的关键词列表
mbti_keywords = df.groupby("mbti")["feature"].apply(list).to_dict()
# 检查是否有16种MBTI
mbti_list = list(mbti_keywords.keys())
if len(mbti_list) != 16:
    print(f"警告：当前数据中有{len(mbti_list)}种MBTI，并非16种")

# ==========================
# 2. 为每个MBTI生成单独的词云图
# ==========================
print("开始生成单个MBTI词云图...")
for i, mbti in enumerate(mbti_list):
    # 获取当前MBTI的关键词（拼接为字符串，词云需要文本输入）
    keywords = mbti_keywords[mbti]
    text = " ".join(keywords)
    
    # 选择颜色映射（循环使用颜色方案）
    cmap = color_maps[i % len(color_maps)]
    # 生成词云（设置尺寸、背景色、颜色映射等）
    wordcloud = WordCloud(
        width=800,
        height=600,
        background_color="white",
        colormap=cmap,
        max_words=10,  # 只显示10个关键词
        contour_width=1,
        contour_color="black",
        font_path="msyh.ttc"  # 支持中文（Windows系统，其他系统可替换为对应字体路径）
    ).generate(text)
    
    # 绘制并保存词云图
    plt.figure(figsize=(10, 8))
    plt.imshow(wordcloud, interpolation="bilinear")
    plt.axis("off")  # 关闭坐标轴
    plt.title(f"{mbti} 关键词词云", fontsize=16, fontweight="bold")
    # 保存图片
    output_path = os.path.join(OUTPUT_DIR, f"{mbti}_wordcloud.png")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"{mbti}词云图已保存：{output_path}")

# ==========================
# 3. 将16种MBTI词云合并为一张图（4×4网格）
# ==========================
print("\n开始生成合并的词云图...")
# 创建4×4的子图布局
fig, axes = plt.subplots(4, 4, figsize=(20, 16))
axes = axes.flatten()  # 将2D数组展平为1D，方便遍历

for i, mbti in enumerate(mbti_list):
    if i >= 16:  # 最多显示16个子图
        break
    # 获取关键词并生成词云
    keywords = mbti_keywords[mbti]
    text = " ".join(keywords)
    cmap = color_maps[i % len(color_maps)]
    wordcloud = WordCloud(
        width=400,
        height=300,
        background_color="white",
        colormap=cmap,
        max_words=10,
        contour_width=1,
        contour_color="black",
        font_path="msyh.ttc"
    ).generate(text)
    
    # 在子图中显示词云
    axes[i].imshow(wordcloud, interpolation="bilinear")
    axes[i].axis("off")
    axes[i].set_title(mbti, fontsize=12, fontweight="bold")

# 隐藏多余的子图（如果MBTI数量不足16）
for i in range(len(mbti_list), 16):
    axes[i].axis("off")

# 设置总标题
fig.suptitle("16种MBTI关键词词云汇总", fontsize=20, fontweight="bold", y=0.95)
# 保存合并后的图片
output_path = os.path.join(OUTPUT_DIR, "all_mbti_wordcloud.png")
plt.tight_layout(rect=[0, 0, 1, 0.92])  # 调整布局，留出总标题空间
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"合并词云图已保存：{output_path}")

print("\n所有词云图生成完成！")