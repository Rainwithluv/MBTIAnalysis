import pandas as pd
import matplotlib.pyplot as plt
import re

# =========================
# 0. 基础设置
# =========================
plt.rcParams["figure.dpi"] = 120
plt.rcParams["font.size"] = 11

# =========================
# 1️⃣ 按 MBTI 计算情绪强度（Empath）
# =========================
df_empath = pd.read_csv(r"D:\code_VScode\python\MBTI\output\mbti_mean.csv", encoding="utf-8")

# 选取情绪相关维度（可在论文中说明选择依据）
emotion_cols = [
    "positive_emotion",
    "negative_emotion",
    "anger",
    "fear",
    "sadness",
    "joy"
]

df_emotion = df_empath[["mbti"] + emotion_cols].copy()
df_emotion["emotion_intensity"] = df_emotion[emotion_cols].mean(axis=1)

# ===== 可视化：情绪强度柱状图 =====
plt.figure(figsize=(10, 4))
plt.bar(df_emotion["mbti"], df_emotion["emotion_intensity"])
plt.title("Emotional Intensity by MBTI Type")
plt.ylabel("Mean Emotional Score")
plt.xlabel("MBTI Type")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# =========================
# 2️⃣ 构建争议词表 & 统计争议性比例
# =========================
df_text = pd.read_excel(r"D:\code_VScode\python\MBTI\reddit_mbti.xlsx")

controversial_words = [
    "violence", "kill", "terrorism", "war", "riot", "crime", "hate",
    "weapon", "attack", "threat", "conflict", "protest", "extremism"
]

pattern = re.compile(r"\b(" + "|".join(controversial_words) + r")\b", re.IGNORECASE)

def contains_controversy(text):
    if not isinstance(text, str):
        return 0
    return 1 if pattern.search(text) else 0

df_text["controversial_flag"] = df_text["body"].apply(contains_controversy)

df_controversy = (
    df_text.groupby("mbti")["controversial_flag"]
    .mean()
    .reset_index()
    .rename(columns={"controversial_flag": "controversial_ratio"})
)

# ===== 可视化：争议性比例柱状图 =====
plt.figure(figsize=(10, 4))
plt.bar(df_controversy["mbti"], df_controversy["controversial_ratio"])
plt.title("Controversial Content Ratio by MBTI Type")
plt.ylabel("Proportion of Controversial Posts")
plt.xlabel("MBTI Type")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# =========================
# 3️⃣ 社交传播倾向指标
# =========================
def social_signal_score(text):
    if not isinstance(text, str):
        return 0
    score = 0
    score += text.count("!")          # 感叹号
    score += text.count("?")          # 问号
    score += len(re.findall(r"\b(we|you|everyone|people)\b", text.lower()))
    score += len(re.findall(r"\b(should|must|need to)\b", text.lower()))
    return score

df_text["social_signal"] = df_text["body"].apply(social_signal_score)

df_social = (
    df_text.groupby("mbti")["social_signal"]
    .mean()
    .reset_index()
)

# ===== 可视化：社交传播倾向柱状图 =====
plt.figure(figsize=(10, 4))
plt.bar(df_social["mbti"], df_social["social_signal"])
plt.title("Social Propagation Tendency by MBTI Type")
plt.ylabel("Mean Social Signal Score")
plt.xlabel("MBTI Type")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
