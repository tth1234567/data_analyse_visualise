"""
警情文本分类 —— 数据预处理

第一步：读取原始数据
把 xlsx 里所有行全部读进来，924条一条不漏。

第二步：字段清理
去掉 bjnr、bjlbmc、bjlxmc 任意一列为空的行（本数据集没有空值，这步是保险）。顺便去掉bjlxmc里的前后空格，因为原始数据里有" 林水管理"这种带空格的异常值。

第三步：文本清洗
对每条 bjnr 做正则处理，提取"报警："之后的核心案情，去掉时间戳、手机号、身份证号、脱敏星号。这是最关键的一步，把噪声去掉只保留有分类价值的文字。

第四步：标签编码
把中文标签转成数字ID。模型只认数字，不认"治安警情"这种字符串。同时保存双向映射，推理时能把数字转回中文。

第五步：分层划分
按8:1:1把数据分成训练/验证/测试三份，stratify保证每个类别的比例在三份里一致。特殊处理了"灾害事故"这种只有1条的极少数类。
"""
'''
原始文件实际有8列，命名规律是警务系统的标准缩写：
实际代码里只用了3列：bjnr（输入文本）、bjlbmc（粗类标签）、bjlxmc（细类标签）。

bjsj报警时间接警时间戳❌ 不用
bjnr报警内容完整接警记录文本✅ 作为输入特征
bjlbdm报警类别代码粗类的数字编码（10/20/30…）❌ 有bjlbmc就不需要
bjlxdm报警类型代码细类的数字编码（100100/200100…）❌ 有bjlxmc就不需要
bjxldm报警细类代码更细一级的编码❌ 527条有值，397条为空，不完整
bjlbmc报警类别名称粗类中文标签（治安警情/刑事案件…）✅ 作为粗类标签
bjlxmc报警类型名称细类中文标签（盗窃/打架斗殴…）✅ 作为细类标签
bjxlmc报警细类名称更细一级的中文标签❌ 全部为空，924条都是NaN
'''
'''
ID              类别              样本数
0               其他报警类别         20
1               刑事案件            149
2               举报线索            40
3               其他               20
4               交通警情            125
5               投诉监督            7
6               消防救援            52
7               灾害事故            1
8               社会联动            58
9               群体事件            40
10              群众求助            112
12              治安警情            320
'''

import os
import re
import json
import pandas as pd
import jieba
from sklearn.model_selection import train_test_split

# ─────────────────────────────────────────────
# 路径配置（只需修改这里）
# ─────────────────────────────────────────────
ROOT     = r"C:\Users\Lenovo\Desktop\data_analyse_visualise"
DATA_DIR = os.path.join(ROOT, "data")
RAW_FILE = os.path.join(DATA_DIR, "bjsj.xlsx")


# ─────────────────────────────────────────────
# 0. 警务领域自定义词典
# ─────────────────────────────────────────────
CUSTOM_WORDS = [
    "打架斗殴", "扰乱秩序", "妨碍公务", "敲诈勒索", "故意毁坏",
    "公私财物", "侵犯人身", "非法侵入", "非法拘禁", "聚众上访",
    "家庭暴力", "色情淫秽", "三元催化", "催化器", "电动车",
    "摩托车", "水电气热", "抢险救援", "安全生产", "食品药品",
]
for w in CUSTOM_WORDS:
    jieba.add_word(w)


# ─────────────────────────────────────────────
# 1. 停用词表
# ─────────────────────────────────────────────
STOPWORDS = set([
    "年", "月", "日", "时", "分", "秒", "今天", "昨天", "今日",
    "的", "了", "着", "过", "和", "与", "或", "及", "等",
    "是", "在", "有", "为", "将", "被", "把", "向", "对",
    "也", "都", "已", "就", "还", "很", "更", "最", "非常",
    "一", "一个", "一些", "其", "其余", "其他", "情况", "不清",
    "报警", "称", "现", "发现", "反映", "表示", "目前",
    "请求", "处理", "出警", "民警",
])


# ─────────────────────────────────────────────
# 2. 文本清洗
# ─────────────────────────────────────────────
def clean_text(raw: str) -> str:
    """
    提取"报警："后的案情描述
    保留金额/楼号等数字，只去掉手机号(11位)、身份证(18位)和脱敏符号
    """
    text = str(raw)

    # ① 提取"报警："后的核心案情
    match = re.search(r'报警[：:](.*)', text, re.DOTALL)
    if match:
        text = match.group(1).strip()

    # ② 去除身份证(18位)、手机号(11位)、脱敏星号、英文字母
    text = re.sub(r'\d{18}', '', text)
    text = re.sub(r'\d{11}', '', text)
    text = re.sub(r'[\*]+\d*', '', text)
    text = re.sub(r'[A-Za-z]', '', text)

    # ③ 统一标点，去空白
    text = re.sub(r'\s+', '', text)
    text = text.strip('，。')

    return text.strip()


# ─────────────────────────────────────────────
# 3. 分词（TF-IDF baseline / 词云用）
# ─────────────────────────────────────────────
def tokenize(text: str) -> list:
    words = jieba.cut(text, cut_all=False)
    return [w.strip() for w in words
            if w.strip() and w.strip() not in STOPWORDS and len(w.strip()) > 1]


# ─────────────────────────────────────────────
# 4. 完整预处理流水线
# ─────────────────────────────────────────────
def preprocess(excel_path: str = RAW_FILE) -> dict:

    # ── 4.1 读取 ─────────────────────────────
    df = pd.read_excel(excel_path)
    print(f"[1/5] 原始数据：{len(df)} 条")

    # ── 4.2 清理字段 ──────────────────────────
    df = df.dropna(subset=['bjnr', 'bjlbmc', 'bjlxmc']).reset_index(drop=True)
    df['bjlxmc'] = df['bjlxmc'].str.strip()
    df['bjlbmc'] = df['bjlbmc'].str.strip()
    print(f"[2/5] 空值清除后：{len(df)} 条")

    # ── 4.3 文本清洗 ──────────────────────────
    df['text_clean'] = df['bjnr'].apply(clean_text)
    df['tokens']     = df['text_clean'].apply(tokenize)
    df = df[df['text_clean'].str.len() > 0].reset_index(drop=True)
    print(f"[3/5] 文本清洗完成，共 {len(df)} 条有效样本")
    print("      清洗样例：")
    for _, row in df.head(3).iterrows():
        print(f"        原文节选：...{str(row['bjnr'])[40:90]}")
        print(f"        清洗结果：{row['text_clean']}")
        print(f"        分词结果：{row['tokens'][:8]}")
        print()

    # ── 4.4 标签编码 ──────────────────────────
    coarse_classes = sorted(df['bjlbmc'].unique())
    fine_classes   = sorted(df['bjlxmc'].unique())
    coarse2id = {c: i for i, c in enumerate(coarse_classes)}
    fine2id   = {c: i for i, c in enumerate(fine_classes)}
    id2coarse = {i: c for c, i in coarse2id.items()}
    id2fine   = {i: c for c, i in fine2id.items()}

    df['coarse_id'] = df['bjlbmc'].map(coarse2id)
    df['fine_id']   = df['bjlxmc'].map(fine2id)

    print(f"[4/5] 标签编码：粗类 {len(coarse_classes)} 类，细类 {len(fine_classes)} 类")

    # ── 4.5 分层划分（兼容极少数类）────────────
    # 策略：样本数 < 3 的粗类直接归入训练集，不参与分层划分
    coarse_counts = df['bjlbmc'].value_counts()
    rare_mask  = df['bjlbmc'].map(coarse_counts) < 3
    rare_df    = df[rare_mask].copy()
    normal_df  = df[~rare_mask].copy()

    if len(rare_df) > 0:
        rare_labels = rare_df['bjlbmc'].unique().tolist()
        print(f"      ⚠ 样本数<3的粗类直接放入训练集：{rare_labels}")

    # 第一刀：80% 训练，20% 临时
    train_df, temp_df = train_test_split(
        normal_df, test_size=0.2, random_state=42,
        stratify=normal_df['coarse_id']
    )

    # 第二刀：检查临时集中每个类是否还有 ≥2 条
    temp_counts  = temp_df['bjlbmc'].value_counts()
    rare_in_temp = temp_counts[temp_counts < 2].index.tolist()

    if rare_in_temp:
        move_mask = temp_df['bjlbmc'].isin(rare_in_temp)
        train_df  = pd.concat([train_df, temp_df[move_mask]], ignore_index=True)
        temp_df   = temp_df[~move_mask].reset_index(drop=True)
        print(f"      ⚠ temp集中样本过少的类移入训练集：{rare_in_temp}")

    # val / test 各取 temp 的一半
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=42,
        stratify=temp_df['coarse_id']
    )

    # 合并极少数类到训练集
    if len(rare_df) > 0:
        train_df = pd.concat([train_df, rare_df], ignore_index=True)

    print(f"[5/5] 数据划分完成：")
    print(f"      训练集 {len(train_df)} 条 | 验证集 {len(val_df)} 条 | 测试集 {len(test_df)} 条")

    # ── 4.6 保存到 data/ 目录 ────────────────
    os.makedirs(DATA_DIR, exist_ok=True)

    df.to_csv(      os.path.join(DATA_DIR, "data_clean.csv"), index=False, encoding="utf-8-sig")
    train_df.to_csv(os.path.join(DATA_DIR, "train.csv"),      index=False, encoding="utf-8-sig")
    val_df.to_csv(  os.path.join(DATA_DIR, "val.csv"),        index=False, encoding="utf-8-sig")
    test_df.to_csv( os.path.join(DATA_DIR, "test.csv"),       index=False, encoding="utf-8-sig")

    with open(os.path.join(DATA_DIR, "label_map.json"), "w", encoding="utf-8") as f:
        json.dump({
            "coarse2id": coarse2id, "id2coarse": id2coarse,
            "fine2id":   fine2id,   "id2fine":   id2fine,
        }, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 文件已保存至 {DATA_DIR}")
    print("   data_clean.csv / train.csv / val.csv / test.csv / label_map.json")

    return {
        "df_clean": df,
        "train": train_df, "val": val_df, "test": test_df,
        "coarse2id": coarse2id, "id2coarse": id2coarse,
        "fine2id": fine2id,     "id2fine":   id2fine,
        "stats": {
            "total":      len(df),
            "n_coarse":   len(coarse_classes),
            "n_fine":     len(fine_classes),
            "train_size": len(train_df),
            "val_size":   len(val_df),
            "test_size":  len(test_df),
        }
    }


# ─────────────────────────────────────────────
# 5. 统计报告
# ─────────────────────────────────────────────
def show_stats(result: dict):
    df = result["df_clean"]
    s  = result["stats"]
    print("\n========== 数据统计报告 ==========")
    print(f"总样本：{s['total']}  粗类：{s['n_coarse']}  细类：{s['n_fine']}")
    print(f"训练/验证/测试：{s['train_size']} / {s['val_size']} / {s['test_size']}")

    lengths = df['text_clean'].str.len()
    print(f"\n清洗后文本长度统计：")
    print(f"  最短 {lengths.min()} 字  最长 {lengths.max()} 字  "
          f"均值 {lengths.mean():.1f} 字  中位数 {lengths.median():.0f} 字")

    print("\n粗类分布：")
    for label, cnt in df['bjlbmc'].value_counts().items():
        bar = "█" * max(1, cnt // 10)
        print(f"  {label:<10} {cnt:>4} 条  {bar}")

    print("\n细类分布（前20）：")
    for label, cnt in df['bjlxmc'].value_counts().head(20).items():
        bar = "█" * max(1, cnt // 2)
        print(f"  {label:<16} {cnt:>4} 条  {bar}")


# ─────────────────────────────────────────────
# 入口
# ─────────────────────────────────────────────
if __name__ == "__main__":
    result = preprocess()
    show_stats(result)