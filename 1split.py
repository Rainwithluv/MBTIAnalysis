import pandas as pd
import os
import warnings
warnings.filterwarnings('ignore')

def split_mbti_files(input_file, output_dir="mbti_split_files"):
    """
    将包含author、body、mbti列的文件按16种MBTI类型拆分为16个文件
    :param input_file: 输入文件路径（支持.xlsx/.csv格式）
    :param output_dir: 输出文件保存的文件夹
    """
    # ====================== 1. 检查输入文件是否存在 ======================
    if not os.path.exists(input_file):
        print(f"错误：输入文件{input_file}不存在！")
        return
    
    # ====================== 2. 创建输出文件夹 ======================
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"创建输出文件夹：{output_dir}")
    
    # ====================== 3. 读取数据 ======================
    # 判断文件格式（xlsx/csv）
    file_ext = os.path.splitext(input_file)[1].lower()
    try:
        if file_ext == ".xlsx":
            df = pd.read_excel(input_file)
        elif file_ext == ".csv":
            # 自动检测编码，解决中文乱码问题
            df = pd.read_csv(input_file, encoding='utf-8-sig')
        else:
            print(f"错误：不支持的文件格式{file_ext}，仅支持.xlsx和.csv！")
            return
    except Exception as e:
        print(f"读取文件失败：{e}")
        return
    
    # ====================== 4. 数据预处理 ======================
    # 检查必要列是否存在
    required_cols = ["author", "body", "mbti"]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"错误：数据中缺少必要列{missing_cols}！")
        return
    
    # 去除空值（mbti为空的行不保存）
    df = df.dropna(subset=["mbti"]).reset_index(drop=True)
    
    # ========== 核心修正：将upper()改为str.upper() ==========
    # 统一MBTI的大小写（如intj→INTJ）
    df["mbti"] = df["mbti"].astype(str).str.strip().str.upper()
    
    # 去除mbti列的无效值（非4位的MBTI类型，如"INTJ-T"→"INTJ"，"无效"→过滤）
    df["mbti"] = df["mbti"].apply(lambda x: x[:4] if len(x) >= 4 and x[:4].isalpha() else None)
    df = df.dropna(subset=["mbti"]).reset_index(drop=True)
    
    # ====================== 5. 获取所有MBTI类型并分组保存 ======================
    mbti_types = df["mbti"].unique()
    print(f"检测到的MBTI类型：{mbti_types}")
    print(f"开始拆分文件，共{len(mbti_types)}种MBTI类型...")
    
    for mbti in mbti_types:
        # 筛选当前MBTI类型的数据
        df_mbti = df[df["mbti"] == mbti].reset_index(drop=True)
        # 定义输出文件路径（与原文件格式一致）
        output_file = os.path.join(output_dir, f"{mbti}{file_ext}")
        # 保存文件
        try:
            if file_ext == ".xlsx":
                df_mbti.to_excel(output_file, index=False)
            else:
                df_mbti.to_csv(output_file, index=False, encoding='utf-8-sig')
            print(f"保存{mbti}类型数据：{output_file}（共{len(df_mbti)}行）")
        except Exception as e:
            print(f"保存{mbti}类型文件失败：{e}")
    
    # ====================== 6. 检查是否覆盖16种MBTI ======================
    # 16种标准MBTI类型
    standard_mbti = [
        "ISTJ", "ISFJ", "INFJ", "INTJ",
        "ISTP", "ISFP", "INFP", "INTP",
        "ESTP", "ESFP", "ENFP", "ENTP",
        "ESTJ", "ESFJ", "ENFJ", "ENTJ"
    ]
    missing_mbti = [m for m in standard_mbti if m not in mbti_types]
    if missing_mbti:
        print(f"\n提示：数据中缺少以下{len(missing_mbti)}种标准MBTI类型：{missing_mbti}")
    else:
        print("\n恭喜：数据覆盖全部16种标准MBTI类型！")
    
    print("\n文件拆分完成！")

# ====================== 调用函数 ======================
if __name__ == "__main__":
    # 替换为你的输入文件路径（支持.xlsx或.csv）
    input_file_path = r"D:\code_VScode\python\MBTI\reddit_mbti.xlsx"  # 或 "mbti_data.csv"
    # 可自定义输出路径，比如：
    # split_mbti_files(input_file_path, output_dir=r"D:\code_VScode\python\MBTI\split_files")
    split_mbti_files(input_file_path, output_dir=r"D:\code_VScode\python\MBTI\split_files")