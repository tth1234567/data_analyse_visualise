"""
警情文本分类 —— 传统机器学习 Baseline（B1）
TF-IDF 特征提取 + SVM 分类器
同时训练粗类和细类两个独立分类器

运行：python baseline_ml.py
依赖：pip install scikit-learn pandas jieba matplotlib seaborn
"""

import os
import json
import jieba
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from matplotlib import rcParams
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    f1_score, classification_report,
    confusion_matrix, accuracy_score
)

rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

ROOT     = r"C:\Users\Lenovo\Desktop\data_analyse_visualise"
DATA_DIR = os.path.join(ROOT, 'data')
OUT_DIR  = os.path.join(ROOT, 'outputs', 'B1_SVM')
os.makedirs(OUT_DIR, exist_ok=True)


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
    "请求", "处理", "出警", "民警",
])


def jieba_tokenize(text: str) -> str:
    """jieba分词，返回空格分隔的词串（TF-IDF vectorizer需要）"""
    words = jieba.cut(str(text), cut_all=False)
    return ' '.join(
        w for w in words
        if w.strip() and w.strip() not in STOPWORDS and len(w.strip()) > 1
    )


def save(fig, filename):
    path = os.path.join(OUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"  ✅ 已保存：{filename}")


# ─────────────────────────────────────────────
# 可视化函数
# ─────────────────────────────────────────────
def plot_confusion(y_true, y_pred, label_names, title, filename, cmap='Blues'):
    cm  = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(max(8, len(label_names)), max(6, len(label_names) * 0.8)))
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap,
                xticklabels=label_names, yticklabels=label_names,
                ax=ax, linewidths=0.5, linecolor='#eeeeee',
                cbar_kws={'shrink': 0.7})
    ax.set_xlabel('预测标签', fontsize=11)
    ax.set_ylabel('真实标签', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.tick_params(axis='x', rotation=30, labelsize=8)
    ax.tick_params(axis='y', rotation=0,  labelsize=8)
    fig.tight_layout()
    save(fig, filename)


def plot_f1_bar(report_dict, id2label, title, filename):
    labels = sorted([int(k) for k in report_dict if k.isdigit()])
    names  = [id2label.get(i, str(i)) for i in labels]
    f1s    = [report_dict[str(i)]['f1-score'] for i in labels]

    sorted_idx = np.argsort(f1s)
    names = [names[i] for i in sorted_idx]
    f1s   = [f1s[i]   for i in sorted_idx]
    colors = ['#2E86AB' if f >= 0.8 else '#F18F01' if f >= 0.6
              else '#C73E1D' for f in f1s]

    fig, ax = plt.subplots(figsize=(11, max(5, len(names) * 0.3)))
    ax.barh(names, f1s, color=colors, edgecolor='white', height=0.65)
    ax.set_xlim(0, 1.1)
    ax.axvline(0.8, color='#2E86AB', linestyle='--', alpha=0.4)
    ax.axvline(0.6, color='#F18F01', linestyle='--', alpha=0.4)
    ax.set_xlabel('F1 Score', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    legend_elements = [
        mpatches.Patch(color='#2E86AB', label='≥0.8'),
        mpatches.Patch(color='#F18F01', label='0.6-0.8'),
        mpatches.Patch(color='#C73E1D', label='<0.6'),
    ]
    ax.legend(handles=legend_elements, fontsize=9)
    ax.tick_params(axis='y', labelsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    fig.tight_layout()
    save(fig, filename)


# ─────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  B1 Baseline：TF-IDF + LinearSVC")
    print("=" * 55)

    # ── 1. 读取数据 ────────────────────────────
    print("\n读取数据...")
    train_df = pd.read_csv(os.path.join(DATA_DIR, 'train.csv'), encoding='utf-8-sig')
    val_df   = pd.read_csv(os.path.join(DATA_DIR, 'val.csv'),   encoding='utf-8-sig')
    test_df  = pd.read_csv(os.path.join(DATA_DIR, 'test.csv'),  encoding='utf-8-sig')

    # 合并训练集和验证集（传统机器学习不需要验证集调参）
    trainval_df = pd.concat([train_df, val_df], ignore_index=True)

    print(f"  训练+验证：{len(trainval_df)} 条")
    print(f"  测试：     {len(test_df)} 条")

    # ── 2. 加载标签映射 ────────────────────────
    with open(os.path.join(DATA_DIR, 'label_map.json'), encoding='utf-8') as f:
        label_map = json.load(f)
    id2coarse = {int(k): v for k, v in label_map['id2coarse'].items()}
    id2fine   = {int(k): v for k, v in label_map['id2fine'].items()}

    # ── 3. 分词（TF-IDF需要词序列）──────────
    print("\n对文本进行 jieba 分词（需要约1分钟）...")
    trainval_tokens = trainval_df['text_clean'].apply(jieba_tokenize)
    test_tokens     = test_df['text_clean'].apply(jieba_tokenize)
    print("  分词完成")

    # ── 4. 构建 TF-IDF + SVM Pipeline ─────────
    # Pipeline：自动把 vectorizer 和 classifier 串联
    # TfidfVectorizer 参数说明：
    #   ngram_range=(1,2)：同时使用单个词和二元词组作为特征
    #   max_features=20000：只保留词频最高的2万个特征，避免维度爆炸
    #   sublinear_tf=True：对词频取对数，缓解高频词主导问题
    # LinearSVC 比 SVC(kernel='rbf') 快很多，适合高维稀疏特征

    print("\n训练粗类分类器...")
    coarse_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            ngram_range  = (1, 2),
            max_features = 20000,
            sublinear_tf = True,
        )),
        ('svm', LinearSVC(
            C            = 1.0,
            max_iter     = 2000,
            class_weight = 'balanced',  # 自动处理类别不平衡
        )),
    ])
    coarse_pipeline.fit(trainval_tokens, trainval_df['coarse_id'])
    print("  粗类训练完成")

    print("训练细类分类器...")
    fine_pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            ngram_range  = (1, 2),
            max_features = 20000,
            sublinear_tf = True,
        )),
        ('svm', LinearSVC(
            C            = 1.0,
            max_iter     = 2000,
            class_weight = 'balanced',
        )),
    ])
    fine_pipeline.fit(trainval_tokens, trainval_df['fine_id'])
    print("  细类训练完成")

    # ── 5. 测试集评估 ──────────────────────────
    print("\n在测试集上评估...")
    coarse_pred = coarse_pipeline.predict(test_tokens)
    fine_pred   = fine_pipeline.predict(test_tokens)
    coarse_gt   = test_df['coarse_id'].values
    fine_gt     = test_df['fine_id'].values

    coarse_weighted_f1 = f1_score(coarse_gt, coarse_pred,
                                  average='weighted', zero_division=0)
    coarse_macro_f1    = f1_score(coarse_gt, coarse_pred,
                                  average='macro', zero_division=0)
    fine_weighted_f1   = f1_score(fine_gt, fine_pred,
                                  average='weighted', zero_division=0)
    fine_macro_f1      = f1_score(fine_gt, fine_pred,
                                  average='macro', zero_division=0)
    coarse_acc = accuracy_score(coarse_gt, coarse_pred)
    fine_acc   = accuracy_score(fine_gt,   fine_pred)

    # 只取测试集中实际出现的类别生成报告
    coarse_labels_in_test = sorted(set(coarse_gt.tolist()) | set(coarse_pred.tolist()))
    fine_labels_in_test   = sorted(set(fine_gt.tolist())   | set(fine_pred.tolist()))

    report_text = f"""
{'='*55}
  [B1_SVM] 测试集评估报告
{'='*55}
  粗类准确率：      {coarse_acc:.4f}
  粗类 Weighted F1：{coarse_weighted_f1:.4f}
  粗类 Macro F1：   {coarse_macro_f1:.4f}

  细类准确率：      {fine_acc:.4f}
  细类 Weighted F1：{fine_weighted_f1:.4f}
  细类 Macro F1：   {fine_macro_f1:.4f}
{'='*55}

【粗类详细报告】
{classification_report(coarse_gt, coarse_pred,
    labels=coarse_labels_in_test,
    target_names=[id2coarse[i] for i in coarse_labels_in_test],
    zero_division=0)}
"""
    print(report_text)

    # 保存文字报告
    with open(os.path.join(OUT_DIR, 'eval_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report_text)

    # 保存汇总数值（消融实验表格用）
    summary = {
        'config':             'B1_SVM',
        'coarse_accuracy':    round(coarse_acc, 4),
        'coarse_weighted_f1': round(coarse_weighted_f1, 4),
        'coarse_macro_f1':    round(coarse_macro_f1, 4),
        'fine_accuracy':      round(fine_acc, 4),
        'fine_weighted_f1':   round(fine_weighted_f1, 4),
        'fine_macro_f1':      round(fine_macro_f1, 4),
    }
    with open(os.path.join(OUT_DIR, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # ── 6. 可视化 ──────────────────────────────
    print("\n生成可视化图表...")

    coarse_names = [id2coarse[i] for i in coarse_labels_in_test]
    plot_confusion(
        coarse_gt, coarse_pred, coarse_names,
        '[B1_SVM] 粗类混淆矩阵（测试集）',
        '01_coarse_confusion_matrix.png'
    )

    coarse_report = classification_report(
        coarse_gt, coarse_pred,
        labels=coarse_labels_in_test,
        output_dict=True, zero_division=0
    )
    plot_f1_bar(
        coarse_report, id2coarse,
        '[B1_SVM] 各粗类 F1（测试集）',
        '02_coarse_f1_bar.png'
    )

    fine_report = classification_report(
        fine_gt, fine_pred,
        labels=fine_labels_in_test,
        output_dict=True, zero_division=0
    )
    plot_f1_bar(
        fine_report, id2fine,
        '[B1_SVM] 各细类 F1（测试集，按F1升序）',
        '03_fine_f1_bar.png'
    )

    print(f"\n🎉 B1 Baseline 完成！输出至：{OUT_DIR}")
    print(f"  eval_report.txt  ← 文字报告")
    print(f"  summary.json     ← 汇总数值")
    print(f"  01_coarse_confusion_matrix.png")
    print(f"  02_coarse_f1_bar.png")
    print(f"  03_fine_f1_bar.png")


if __name__ == '__main__':
    main()