import pandas as pd
import glob
from empath import Empath
import os
from tqdm import tqdm

# ==========================
# 配置
# ==========================
input_folder = r"D:\code_VScode\python\MBTI\split_files"   # 存放16个xlsx文件的文件夹
output_file = r"D:\code_VScode\python\MBTI\output\mbti_empath_features.csv"

# 初始化Empath
lexicon = Empath()

# ==========================
# 批量读取XLSX文件
# ==========================
all_files = glob.glob(os.path.join(input_folder, "*.xlsx"))

if not all_files:
    print(f"错误：在{input_folder}中未找到任何.xlsx文件！")
    exit(1)

dfs = []
for f in all_files:
    print(f"读取文件: {f}")
    df = pd.read_excel(f)
    dfs.append(df)

# 合并所有文件
data = pd.concat(dfs, ignore_index=True)
print(f"总数据量: {len(data)} 行")

# ==========================
# 文本清洗（增强版）
# ==========================
def clean_text(text):
    if pd.isna(text):
        return ""
    # 转为字符串并清理空白字符
    text = str(text).replace("\n", " ").strip()
    # 若文本为空，返回空字符串
    return text if text else ""

data["body_clean"] = data["body"].apply(clean_text)

# ==========================
# 提取心理特征（修复None值问题）
# ==========================
def extract_empath_features(text):
    """
    提取Empath特征，确保返回字典（即使解析失败）
    :param text: 清洗后的文本
    :return: Empath特征字典（空字典如果解析失败/文本为空）
    """
    # 空文本直接返回空字典
    if not text:
        return {}
    try:
        # 调用Empath分析，normalize=True表示归一化
        features = lexicon.analyze(text, normalize=True)
        # 处理Empath返回None的情况
        return features if isinstance(features, dict) else {}
    except Exception as e:
        # 捕获异常，返回空字典
        print(f"解析文本失败：{e}，文本内容：{text[:50]}...")
        return {}

# 对数据量较大的情况，使用 tqdm 监控进度
tqdm.pandas()

print("开始提取Empath特征...")
# 应用特征提取函数
empath_features = data["body_clean"].progress_apply(extract_empath_features)

# ==========================
# 修复：处理empath_features中的None值（确保全是字典）
# ==========================
# 将None替换为空字典
empath_features = empath_features.apply(lambda x: x if isinstance(x, dict) else {})

# empath_features 是字典，需要展开成 DataFrame
empath_df = pd.DataFrame(list(empath_features))
print(f"特征维度: {empath_df.shape[1]}")

# ==========================
# 合并MBTI类型
# ==========================
# 确保保留必要的列（author、mbti）
final_df = pd.concat([
    data[["author", "mbti"]].reset_index(drop=True),  # 重置索引防止对齐错误
    empath_df.reset_index(drop=True)
], axis=1)

# ==========================
# 保存结果
# ==========================
# 创建输出目录（如果不存在）
output_dir = os.path.dirname(output_file)
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

final_df.to_csv(output_file, index=False, encoding="utf-8-sig")
print(f"特征提取完成，已保存到 {output_file}")