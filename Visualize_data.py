"""
警情文本分类 —— 数据可视化
运行时机：preprocess.py 之后，任何模型训练之前
输出目录：outputs/data_vis/
依赖安装：pip install pandas matplotlib seaborn jieba wordcloud
"""

import os
import json
import re
import jieba
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from collections import Counter
from wordcloud import WordCloud
from matplotlib import rcParams

# ─────────────────────────────────────────────
# 路径配置（与 preprocess.py 保持一致）
# ─────────────────────────────────────────────
ROOT     = r"C:\Users\Lenovo\Desktop\data_analyse_visualise"
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR  = os.path.join(ROOT, "outputs", "data_vis")
os.makedirs(OUT_DIR, exist_ok=True)

# 中文字体配置
rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# 统一配色方案
PALETTE_11 = [
    '#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#3B1F2B',
    '#44BBA4', '#E94F37', '#393E41', '#F5A623', '#7B2D8B', '#B5C9C3'
]


# ─────────────────────────────────────────────
# 停用词（与 preprocess.py 一致）
# ─────────────────────────────────────────────
STOPWORDS = set([
    "年", "月", "日", "时", "分", "秒", "今天", "昨天", "今日",
    "的", "了", "着", "过", "和", "与", "或", "及", "等",
    "是", "在", "有", "为", "将", "被", "把", "向", "对",
    "也", "都", "已", "就", "还", "很", "更", "最", "非常",
    "一", "一个", "一些", "其", "其余", "其他", "情况", "不清",
    "报警", "称", "现", "发现", "反映", "表示", "目前",
    "请求", "处理", "出警", "民警", "XX", "x", "X",
])


def save(fig, filename):
    """统一保存图片"""
    path = os.path.join(OUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"  ✅ 已保存：{filename}")


# ─────────────────────────────────────────────
# 图1：粗类样本分布柱状图
# ─────────────────────────────────────────────
def plot_coarse_dist(df):
    print("[1/7] 绘制粗类样本分布图...")
    counts = df['bjlbmc'].value_counts().sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(counts.index, counts.values,
                   color=PALETTE_11[:len(counts)], edgecolor='white', height=0.6)

    # 数值标签
    for bar, val in zip(bars, counts.values):
        ax.text(val + 2, bar.get_y() + bar.get_height() / 2,
                f'{val}', va='center', fontsize=10, color='#333333')

    ax.set_xlabel('样本数量', fontsize=12)
    ax.set_title('警情粗类样本分布\n（类别不平衡明显，治安警情占比最高）',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xlim(0, counts.max() * 1.15)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='x', alpha=0.3, linestyle='--')

    # 添加占比标注
    total = counts.sum()
    for bar, val in zip(bars, counts.values):
        pct = val / total * 100
        ax.text(val + counts.max() * 0.06, bar.get_y() + bar.get_height() / 2,
                f'({pct:.1f}%)', va='center', fontsize=8, color='#888888')

    fig.tight_layout()
    save(fig, '01_coarse_distribution.png')


# ─────────────────────────────────────────────
# 图2：细类样本分布图（长尾分布）
# ─────────────────────────────────────────────
def plot_fine_dist(df):
    print("[2/7] 绘制细类样本分布图...")
    counts = df['bjlxmc'].value_counts().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(14, 8))

    # 颜色：样本数<5的标红，5-20的标橙，>20的标蓝
    colors = []
    for v in counts.values:
        if v < 5:
            colors.append('#C73E1D')
        elif v < 20:
            colors.append('#F18F01')
        else:
            colors.append('#2E86AB')

    bars = ax.bar(range(len(counts)), counts.values,
                  color=colors, edgecolor='white', width=0.7)

    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels(counts.index, rotation=75, ha='right', fontsize=7)
    ax.set_ylabel('样本数量', fontsize=12)
    ax.set_title('警情细类样本分布（长尾分布）\n颜色标注：蓝色≥20条  橙色5-19条  红色<5条',
                 fontsize=13, fontweight='bold', pad=15)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    # 图例
    legend_elements = [
        mpatches.Patch(color='#2E86AB', label='≥20条'),
        mpatches.Patch(color='#F18F01', label='5-19条'),
        mpatches.Patch(color='#C73E1D', label='<5条（极少数类）'),
    ]
    ax.legend(handles=legend_elements, fontsize=10, loc='upper right')

    fig.tight_layout()
    save(fig, '02_fine_distribution.png')


# ─────────────────────────────────────────────
# 图3：文本长度分布直方图
# ─────────────────────────────────────────────
def plot_length_dist(df):
    print("[3/7] 绘制文本长度分布直方图...")
    lengths = df['text_clean'].str.len()

    fig, ax = plt.subplots(figsize=(10, 5))
    n, bins, patches = ax.hist(lengths, bins=40, color='#2E86AB',
                                edgecolor='white', alpha=0.85)

    # 标注关键统计量
    mean_len   = lengths.mean()
    median_len = lengths.median()
    ax.axvline(mean_len,   color='#C73E1D', linestyle='--', lw=1.5,
               label=f'均值 {mean_len:.0f} 字')
    ax.axvline(median_len, color='#F18F01', linestyle='--', lw=1.5,
               label=f'中位数 {median_len:.0f} 字')
    ax.axvline(128, color='#44BBA4', linestyle='-', lw=2,
               label='max_length=128（模型截断点）')

    ax.set_xlabel('文本字符数', fontsize=12)
    ax.set_ylabel('样本数量',   fontsize=12)
    ax.set_title('清洗后警情文本长度分布\n（绝大多数样本在128字以内，验证截断设置合理）',
                 fontsize=13, fontweight='bold', pad=15)
    ax.legend(fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    fig.tight_layout()
    save(fig, '03_text_length_distribution.png')


# ─────────────────────────────────────────────
# 图4：词云图
# ─────────────────────────────────────────────
def plot_wordcloud(df):
    print("[4/7] 绘制词云图...")

    # 分词并过滤
    all_words = []
    for text in df['text_clean']:
        words = jieba.cut(str(text), cut_all=False)
        for w in words:
            w = w.strip()
            if w and w not in STOPWORDS and len(w) > 1:
                all_words.append(w)

    word_freq = Counter(all_words)

    # 尝试找系统字体
    font_candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    font_path = None
    for fp in font_candidates:
        if os.path.exists(fp):
            font_path = fp
            break

    wc_kwargs = dict(
        width=900, height=500,
        background_color='white',
        max_words=120,
        colormap='Blues',
        prefer_horizontal=0.85,
    )
    if font_path:
        wc_kwargs['font_path'] = font_path

    wc = WordCloud(**wc_kwargs).generate_from_frequencies(word_freq)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    ax.set_title('警情文本高频词词云\n（词越大出现频率越高）',
                 fontsize=14, fontweight='bold', pad=15)
    fig.tight_layout()
    save(fig, '04_wordcloud.png')


# ─────────────────────────────────────────────
# 图5：训练/验证/测试集分布对比
# ─────────────────────────────────────────────
def plot_split_dist(train_df, val_df, test_df):
    print("[5/7] 绘制数据集划分分布对比图...")

    coarse_classes = sorted(train_df['bjlbmc'].unique())
    x = np.arange(len(coarse_classes))
    width = 0.25

    def get_pcts(df):
        total = len(df)
        return [len(df[df['bjlbmc'] == c]) / total * 100
                for c in coarse_classes]

    train_pcts = get_pcts(train_df)
    val_pcts   = get_pcts(val_df)
    test_pcts  = get_pcts(test_df)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x - width, train_pcts, width, label=f'训练集（{len(train_df)}条）',
           color='#2E86AB', edgecolor='white')
    ax.bar(x,         val_pcts,   width, label=f'验证集（{len(val_df)}条）',
           color='#44BBA4', edgecolor='white')
    ax.bar(x + width, test_pcts,  width, label=f'测试集（{len(test_df)}条）',
           color='#F18F01', edgecolor='white')

    ax.set_xticks(x)
    ax.set_xticklabels(coarse_classes, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('占该集合比例（%）', fontsize=12)
    ax.set_title('训练/验证/测试集粗类分布对比\n（分层抽样保证三个集合类别比例一致）',
                 fontsize=13, fontweight='bold', pad=15)
    ax.legend(fontsize=10)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    fig.tight_layout()
    save(fig, '05_split_distribution.png')


# ─────────────────────────────────────────────
# 图6：粗类-细类层级关系热力图
# ─────────────────────────────────────────────
def plot_hierarchy_heatmap(df):
    print("[6/7] 绘制粗类-细类层级关系热力图...")

    # 构建粗类×细类计数矩阵
    pivot = df.pivot_table(index='bjlbmc', columns='bjlxmc',
                           aggfunc='size', fill_value=0)

    fig, ax = plt.subplots(figsize=(20, 7))
    sns.heatmap(
        pivot,
        ax=ax,
        cmap='Blues',
        linewidths=0.3,
        linecolor='#eeeeee',
        annot=False,          # 细类太多，不显示数字
        cbar_kws={'label': '样本数量', 'shrink': 0.6},
    )
    ax.set_xlabel('细类（bjlxmc）', fontsize=11)
    ax.set_ylabel('粗类（bjlbmc）', fontsize=11)
    ax.set_title('粗类与细类从属关系热力图\n（颜色越深表示该粗类下该细类样本越多）',
                 fontsize=13, fontweight='bold', pad=15)
    ax.tick_params(axis='x', labelsize=6.5, rotation=75)
    ax.tick_params(axis='y', labelsize=9,  rotation=0)

    fig.tight_layout()
    save(fig, '06_hierarchy_heatmap.png')


# ─────────────────────────────────────────────
# 图7：各粗类文本长度箱线图
# ─────────────────────────────────────────────
def plot_length_boxplot(df):
    print("[7/7] 绘制各粗类文本长度箱线图...")

    df = df.copy()
    df['text_len'] = df['text_clean'].str.len()

    # 按粗类中位数排序
    order = (df.groupby('bjlbmc')['text_len']
               .median()
               .sort_values(ascending=False)
               .index.tolist())

    fig, ax = plt.subplots(figsize=(12, 6))
    data_by_class = [df[df['bjlbmc'] == c]['text_len'].values for c in order]

    bp = ax.boxplot(
        data_by_class,
        patch_artist=True,
        medianprops=dict(color='#C73E1D', linewidth=2),
        whiskerprops=dict(color='#555555'),
        capprops=dict(color='#555555'),
        flierprops=dict(marker='o', markersize=3,
                        markerfacecolor='#aaaaaa', alpha=0.5),
    )
    for patch, color in zip(bp['boxes'], PALETTE_11):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, rotation=30, ha='right', fontsize=9)
    ax.set_ylabel('文本字符数', fontsize=12)
    ax.set_title('各粗类警情文本长度分布（箱线图）\n（红线为中位数，箱体为25%-75%分位数）',
                 fontsize=13, fontweight='bold', pad=15)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=0.3, linestyle='--')

    fig.tight_layout()
    save(fig, '07_length_boxplot_by_class.png')


# ─────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────
def main():
    print("=" * 50)
    print("  警情数据可视化")
    print("=" * 50)

    # 读取预处理后的数据
    clean_path = os.path.join(DATA_DIR, "data_clean.csv")
    train_path = os.path.join(DATA_DIR, "train.csv")
    val_path   = os.path.join(DATA_DIR, "val.csv")
    test_path  = os.path.join(DATA_DIR, "test.csv")

    for p in [clean_path, train_path, val_path, test_path]:
        if not os.path.exists(p):
            print(f"❌ 找不到文件：{p}")
            print("   请先运行 preprocess.py")
            return

    df       = pd.read_csv(clean_path,  encoding='utf-8-sig')
    train_df = pd.read_csv(train_path,  encoding='utf-8-sig')
    val_df   = pd.read_csv(val_path,    encoding='utf-8-sig')
    test_df  = pd.read_csv(test_path,   encoding='utf-8-sig')

    # 去除字段空格（防御性处理）
    for d in [df, train_df, val_df, test_df]:
        d['bjlbmc'] = d['bjlbmc'].str.strip()
        d['bjlxmc'] = d['bjlxmc'].str.strip()

    print(f"\n数据加载完成：共 {len(df)} 条")
    print(f"输出目录：{OUT_DIR}\n")

    plot_coarse_dist(df)
    plot_fine_dist(df)
    plot_length_dist(df)
    plot_wordcloud(df)
    plot_split_dist(train_df, val_df, test_df)
    plot_hierarchy_heatmap(df)
    plot_length_boxplot(df)

    print(f"\n🎉 全部完成！7张图已保存至：{OUT_DIR}")


if __name__ == "__main__":
    main()