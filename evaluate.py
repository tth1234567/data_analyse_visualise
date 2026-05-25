# ⚠️ 环境变量必须最先设置
import os
ROOT        = r"C:\Users\Lenovo\Desktop\data_analyse_visualise"
MODEL_CACHE = os.path.join(ROOT, 'model_cache')
os.environ['HF_ENDPOINT']           = 'https://hf-mirror.com'
os.environ['HF_HOME']               = MODEL_CACHE
os.environ['HUGGINGFACE_HUB_CACHE'] = os.path.join(MODEL_CACHE, 'hub')

"""
警情文本分类 —— 评估脚本
读取 train.py 保存的最优模型，在测试集上评估，生成报告所需的全部可视化。

修改顶部 CONFIG 变量选择要评估哪个实验：
    'V1' / 'V2' / 'V3' / 'Final'
"""

# ─────────────────────────────────────────────
# ★ 修改这里选择要评估的实验 ★
# ─────────────────────────────────────────────
CONFIG = 'Final'

import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from matplotlib import rcParams
from transformers import AutoTokenizer
from sklearn.metrics import (
    f1_score, classification_report,
    confusion_matrix, accuracy_score
)
from sklearn.manifold import TSNE
from dataset import build_dataloaders, load_label_map
from model import PoliceClassifier

rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

DATA_DIR = os.path.join(ROOT, 'data')
OUT_DIR  = os.path.join(ROOT, 'outputs', CONFIG)
VIS_DIR  = os.path.join(OUT_DIR, 'eval_vis')
os.makedirs(VIS_DIR, exist_ok=True)

CONFIG_MAP = {
    'V1':    dict(use_attention_pooling=False, use_hmtl=False),
    'V2':    dict(use_attention_pooling=False, use_hmtl=True),
    'V3':    dict(use_attention_pooling=True,  use_hmtl=True),
    'Final': dict(use_attention_pooling=True,  use_hmtl=True),
}

BATCH_SIZE  = 16
MAX_LENGTH  = 128
LORA_RANK   = 8


def save(fig, filename):
    path = os.path.join(VIS_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close(fig)
    print(f"  ✅ 已保存：{filename}")


# ─────────────────────────────────────────────
# 推理：收集测试集全部预测结果
# ─────────────────────────────────────────────
@torch.no_grad()
def run_inference(model, loader, device, cfg, fine2coarse):
    model.eval()
    all_coarse_gt, all_coarse_pred = [], []
    all_fine_gt,   all_fine_pred   = [], []
    all_features   = []   # 用于 t-SNE
    all_attn_weights = []  # 用于注意力热力图（V3/Final）
    all_texts      = []

    for batch in loader:
        input_ids      = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        coarse_labels  = batch['coarse_label'].to(device)
        fine_labels    = batch['fine_label'].to(device)

        coarse_logits, fine_logits = model(input_ids, attention_mask)

        # 收集特征向量（池化后的向量，用于t-SNE）
        outputs = model.backbone(input_ids=input_ids,
                                 attention_mask=attention_mask)
        hidden  = outputs.last_hidden_state
        if cfg['use_attention_pooling']:
            feat = model.attn_pool(hidden, attention_mask)
            # 同时收集注意力权重
            weights = model.get_attention_weights(input_ids, attention_mask)
            all_attn_weights.append(weights.cpu())
        else:
            seq_len = attention_mask.sum(dim=1) - 1
            feat = hidden[
                torch.arange(hidden.size(0), device=device), seq_len
            ]
        all_features.append(feat.cpu().float())

        fine_pred = fine_logits.argmax(dim=1).cpu().numpy()
        if cfg['use_hmtl'] and coarse_logits is not None:
            coarse_pred = coarse_logits.argmax(dim=1).cpu().numpy()
        else:
            coarse_pred = np.array([fine2coarse.get(p, 0) for p in fine_pred])

        all_fine_gt.extend(fine_labels.cpu().numpy())
        all_fine_pred.extend(fine_pred)
        all_coarse_gt.extend(coarse_labels.cpu().numpy())
        all_coarse_pred.extend(coarse_pred)

    all_features = torch.cat(all_features, dim=0).numpy()
    if all_attn_weights:
        all_attn_weights = torch.cat(all_attn_weights, dim=0).numpy()
    else:
        all_attn_weights = None

    return {
        'coarse_gt':    np.array(all_coarse_gt),
        'coarse_pred':  np.array(all_coarse_pred),
        'fine_gt':      np.array(all_fine_gt),
        'fine_pred':    np.array(all_fine_pred),
        'features':     all_features,
        'attn_weights': all_attn_weights,
    }


# ─────────────────────────────────────────────
# 图1：粗类混淆矩阵
# ─────────────────────────────────────────────
def plot_coarse_confusion(results, id2coarse):
    print("[1/6] 绘制粗类混淆矩阵...")
    labels     = sorted(id2coarse.keys())
    label_names = [id2coarse[i] for i in labels]

    cm = confusion_matrix(results['coarse_gt'], results['coarse_pred'],
                          labels=labels)

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=label_names, yticklabels=label_names,
        ax=ax, linewidths=0.5, linecolor='#eeeeee',
        cbar_kws={'shrink': 0.7},
    )
    ax.set_xlabel('预测标签', fontsize=12)
    ax.set_ylabel('真实标签', fontsize=12)
    ax.set_title(f'[{CONFIG}] 粗类混淆矩阵（测试集）', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=30, labelsize=9)
    ax.tick_params(axis='y', rotation=0,  labelsize=9)
    fig.tight_layout()
    save(fig, '01_coarse_confusion_matrix.png')


# ─────────────────────────────────────────────
# 图2：细类混淆矩阵（只展示预测最差的15个类）
# ─────────────────────────────────────────────
def plot_fine_confusion(results, id2fine):
    print("[2/6] 绘制细类混淆矩阵（最差15类）...")

    # 找出 F1 最低的15个细类
    report = classification_report(
        results['fine_gt'], results['fine_pred'],
        output_dict=True, zero_division=0
    )
    class_f1 = {int(k): v['f1-score']
                for k, v in report.items()
                if k.isdigit()}
    worst15  = sorted(class_f1, key=class_f1.get)[:15]
    worst15  = sorted(worst15)

    # 只取这15类的样本
    mask = np.isin(results['fine_gt'], worst15)
    gt   = results['fine_gt'][mask]
    pred = results['fine_pred'][mask]

    # 把pred中不在worst15的映射到最近的类（防止混淆矩阵维度不匹配）
    pred_clipped = np.where(np.isin(pred, worst15), pred, worst15[0])

    label_names = [id2fine[i] for i in worst15]
    cm = confusion_matrix(gt, pred_clipped, labels=worst15)

    fig, ax = plt.subplots(figsize=(13, 10))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Oranges',
        xticklabels=label_names, yticklabels=label_names,
        ax=ax, linewidths=0.5, linecolor='#eeeeee',
        cbar_kws={'shrink': 0.7},
    )
    ax.set_xlabel('预测标签', fontsize=11)
    ax.set_ylabel('真实标签', fontsize=11)
    ax.set_title(f'[{CONFIG}] 细类混淆矩阵（F1最低15类，测试集）',
                 fontsize=13, fontweight='bold')
    ax.tick_params(axis='x', rotation=45, labelsize=8)
    ax.tick_params(axis='y', rotation=0,  labelsize=8)
    fig.tight_layout()
    save(fig, '02_fine_confusion_matrix_worst15.png')


# ─────────────────────────────────────────────
# 图3：各粗类 F1 柱状图
# ─────────────────────────────────────────────
def plot_coarse_f1_bar(results, id2coarse):
    print("[3/6] 绘制粗类 F1 柱状图...")
    report = classification_report(
        results['coarse_gt'], results['coarse_pred'],
        output_dict=True, zero_division=0
    )
    labels = sorted([int(k) for k in report if k.isdigit()])
    names  = [id2coarse.get(i, str(i)) for i in labels]
    f1s    = [report[str(i)]['f1-score'] for i in labels]

    colors = ['#2E86AB' if f >= 0.8 else '#F18F01' if f >= 0.6
              else '#C73E1D' for f in f1s]

    fig, ax = plt.subplots(figsize=(11, 6))
    bars = ax.barh(names, f1s, color=colors, edgecolor='white', height=0.6)

    for bar, f in zip(bars, f1s):
        ax.text(f + 0.01, bar.get_y() + bar.get_height() / 2,
                f'{f:.3f}', va='center', fontsize=9)

    ax.set_xlim(0, 1.1)
    ax.axvline(0.8, color='#2E86AB', linestyle='--', alpha=0.5, label='F1=0.8')
    ax.axvline(0.6, color='#F18F01', linestyle='--', alpha=0.5, label='F1=0.6')
    ax.set_xlabel('F1 Score', fontsize=12)
    ax.set_title(f'[{CONFIG}] 各粗类 F1（测试集）', fontsize=13, fontweight='bold')
    legend_elements = [
        mpatches.Patch(color='#2E86AB', label='≥0.8  优秀'),
        mpatches.Patch(color='#F18F01', label='0.6-0.8  一般'),
        mpatches.Patch(color='#C73E1D', label='<0.6  较差'),
    ]
    ax.legend(handles=legend_elements, fontsize=9, loc='lower right')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    fig.tight_layout()
    save(fig, '03_coarse_f1_bar.png')


# ─────────────────────────────────────────────
# 图4：各细类 F1 柱状图（按F1排序）
# ─────────────────────────────────────────────
def plot_fine_f1_bar(results, id2fine):
    print("[4/6] 绘制细类 F1 柱状图...")
    report = classification_report(
        results['fine_gt'], results['fine_pred'],
        output_dict=True, zero_division=0
    )
    labels = sorted([int(k) for k in report if k.isdigit()])
    names  = [id2fine.get(i, str(i)) for i in labels]
    f1s    = [report[str(i)]['f1-score'] for i in labels]

    # 按F1升序排列
    sorted_idx = np.argsort(f1s)
    names = [names[i] for i in sorted_idx]
    f1s   = [f1s[i]   for i in sorted_idx]
    colors = ['#2E86AB' if f >= 0.8 else '#F18F01' if f >= 0.6
              else '#C73E1D' for f in f1s]

    fig, ax = plt.subplots(figsize=(12, max(8, len(names) * 0.28)))
    ax.barh(names, f1s, color=colors, edgecolor='white', height=0.7)

    ax.set_xlim(0, 1.1)
    ax.axvline(0.8, color='#2E86AB', linestyle='--', alpha=0.4)
    ax.axvline(0.6, color='#F18F01', linestyle='--', alpha=0.4)
    ax.set_xlabel('F1 Score', fontsize=11)
    ax.set_title(f'[{CONFIG}] 各细类 F1（测试集，按F1升序）',
                 fontsize=13, fontweight='bold')
    ax.tick_params(axis='y', labelsize=7)
    legend_elements = [
        mpatches.Patch(color='#2E86AB', label='≥0.8'),
        mpatches.Patch(color='#F18F01', label='0.6-0.8'),
        mpatches.Patch(color='#C73E1D', label='<0.6'),
    ]
    ax.legend(handles=legend_elements, fontsize=9)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    fig.tight_layout()
    save(fig, '04_fine_f1_bar.png')


# ─────────────────────────────────────────────
# 图5：t-SNE 特征聚类图
# ─────────────────────────────────────────────
def plot_tsne(results, id2coarse):
    print("[5/6] 绘制 t-SNE 特征聚类图（需要1-2分钟）...")

    features = results['features']   # [n_samples, hidden_size]
    labels   = results['coarse_gt']  # [n_samples]

    # t-SNE 降维到2D
    tsne = TSNE(n_components=2, random_state=42,
                perplexity=min(30, len(features) - 1),
                n_iter=1000)
    embedded = tsne.fit_transform(features)  # [n_samples, 2]

    n_classes = len(id2coarse)
    cmap = plt.cm.get_cmap('tab20', n_classes)

    fig, ax = plt.subplots(figsize=(11, 9))
    for class_id in sorted(id2coarse.keys()):
        mask = labels == class_id
        if mask.sum() == 0:
            continue
        ax.scatter(
            embedded[mask, 0], embedded[mask, 1],
            c=[cmap(class_id)], label=id2coarse[class_id],
            s=60, alpha=0.75, edgecolors='white', linewidths=0.3,
        )

    ax.set_title(f'[{CONFIG}] t-SNE 特征分布（测试集，按粗类着色）',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=8, loc='best', ncol=2,
              framealpha=0.8, markerscale=1.2)
    ax.set_xlabel('t-SNE 维度1', fontsize=11)
    ax.set_ylabel('t-SNE 维度2', fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    save(fig, '05_tsne_features.png')


# ─────────────────────────────────────────────
# 图6：注意力热力图（V3/Final专用）
# ─────────────────────────────────────────────
def plot_attention_heatmap(results, tokenizer, test_loader, id2coarse, id2fine):
    print("[6/6] 绘制注意力热力图...")

    if results['attn_weights'] is None:
        print("  跳过（当前配置未使用注意力池化）")
        return

    # 从测试集取前8条样本
    batch   = next(iter(test_loader))
    n_show  = min(6, len(batch['input_ids']))

    attn_weights  = results['attn_weights'][:n_show]   # [n, seq_len]
    coarse_gt     = results['coarse_gt'][:n_show]
    coarse_pred   = results['coarse_pred'][:n_show]
    fine_gt       = results['fine_gt'][:n_show]
    fine_pred     = results['fine_pred'][:n_show]
    input_ids     = batch['input_ids'][:n_show]

    fig, axes = plt.subplots(n_show, 1, figsize=(16, n_show * 2.2))
    if n_show == 1:
        axes = [axes]

    for i in range(n_show):
        # 解码token序列，去掉padding
        ids    = input_ids[i].tolist()
        tokens = tokenizer.convert_ids_to_tokens(ids)

        # 找到非padding的位置
        valid_len = sum(1 for t in tokens if t != tokenizer.pad_token
                        and t != '<|endoftext|>')
        valid_len = min(valid_len, 40)   # 最多展示40个token

        tokens  = tokens[:valid_len]
        weights = attn_weights[i, :valid_len]

        # 归一化到[0,1]
        weights = (weights - weights.min()) / (weights.max() - weights.min() + 1e-8)

        ax = axes[i]
        # 画热力图条
        ax.imshow(weights[np.newaxis, :], cmap='YlOrRd',
                  aspect='auto', vmin=0, vmax=1)

        # 标注token文字
        for j, (tok, w) in enumerate(zip(tokens, weights)):
            color = 'white' if w > 0.6 else 'black'
            # 清理token显示（去掉特殊前缀）
            display = tok.replace('Ġ', '').replace('▁', '')
            ax.text(j, 0, display, ha='center', va='center',
                    fontsize=8, color=color, fontweight='bold')

        correct = '✓' if coarse_pred[i] == coarse_gt[i] else '✗'
        ax.set_title(
            f"样本{i+1} | 真实：{id2coarse.get(coarse_gt[i], '?')}/"
            f"{id2fine.get(fine_gt[i], '?')} | "
            f"预测：{id2coarse.get(coarse_pred[i], '?')}/"
            f"{id2fine.get(fine_pred[i], '?')} {correct}",
            fontsize=9, loc='left'
        )
        ax.set_yticks([])
        ax.set_xticks([])

    fig.suptitle(f'[{CONFIG}] 注意力权重热力图\n（颜色越深=模型越关注该位置）',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    save(fig, '06_attention_heatmap.png')


# ─────────────────────────────────────────────
# 打印并保存文字报告
# ─────────────────────────────────────────────
def print_and_save_report(results, id2coarse, id2fine):
    coarse_weighted_f1 = f1_score(results['coarse_gt'], results['coarse_pred'],
                                  average='weighted', zero_division=0)
    coarse_macro_f1    = f1_score(results['coarse_gt'], results['coarse_pred'],
                                  average='macro', zero_division=0)
    fine_weighted_f1   = f1_score(results['fine_gt'], results['fine_pred'],
                                  average='weighted', zero_division=0)
    fine_macro_f1      = f1_score(results['fine_gt'], results['fine_pred'],
                                  average='macro', zero_division=0)
    coarse_acc = accuracy_score(results['coarse_gt'], results['coarse_pred'])
    fine_acc   = accuracy_score(results['fine_gt'],   results['fine_pred'])

    report = f"""
{'='*55}
  [{CONFIG}] 测试集评估报告
{'='*55}
  粗类准确率：    {coarse_acc:.4f}
  粗类 Weighted F1：{coarse_weighted_f1:.4f}
  粗类 Macro F1：   {coarse_macro_f1:.4f}

  细类准确率：    {fine_acc:.4f}
  细类 Weighted F1：{fine_weighted_f1:.4f}
  细类 Macro F1：   {fine_macro_f1:.4f}
{'='*55}

【粗类详细报告】
{classification_report(results['coarse_gt'], results['coarse_pred'],
    labels=sorted(set(results['coarse_gt'].tolist()) | set(results['coarse_pred'].tolist())),
    target_names=[id2coarse[i] for i in sorted(set(results['coarse_gt'].tolist()) | set(results['coarse_pred'].tolist()))],
    zero_division=0)}
"""
    print(report)

    # 保存到文件
    report_path = os.path.join(VIS_DIR, 'eval_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"  ✅ 文字报告已保存：eval_report.txt")

    # 保存汇总数值（消融实验表格用）
    summary = {
        'config':            CONFIG,
        'coarse_accuracy':   round(coarse_acc, 4),
        'coarse_weighted_f1':round(coarse_weighted_f1, 4),
        'coarse_macro_f1':   round(coarse_macro_f1, 4),
        'fine_accuracy':     round(fine_acc, 4),
        'fine_weighted_f1':  round(fine_weighted_f1, 4),
        'fine_macro_f1':     round(fine_macro_f1, 4),
    }
    with open(os.path.join(VIS_DIR, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"  ✅ 汇总数值已保存：summary.json")

    return summary


# ─────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────
def evaluate():
    cfg = CONFIG_MAP[CONFIG]
    print("=" * 55)
    print(f"  评估配置：{CONFIG}")
    print("=" * 55)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── 1. 标签映射 ────────────────────────────
    label_map = load_label_map(DATA_DIR)
    n_coarse  = len(label_map['coarse2id'])
    n_fine    = len(label_map['fine2id'])
    id2coarse = label_map['id2coarse']
    id2fine   = label_map['id2fine']

    df_clean    = pd.read_csv(os.path.join(DATA_DIR, 'data_clean.csv'),
                              encoding='utf-8-sig')
    fine2coarse = {}
    for _, row in df_clean.iterrows():
        fine2coarse[int(row['fine_id'])] = int(row['coarse_id'])

    # ── 2. Tokenizer & DataLoader ──────────────
    print("\n加载 Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        'Qwen/Qwen2.5-0.5B',
        trust_remote_code=True,
        cache_dir=os.path.join(MODEL_CACHE, 'hub'),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    _, _, test_loader = build_dataloaders(
        tokenizer, DATA_DIR, BATCH_SIZE, MAX_LENGTH
    )

    # ── 3. 加载最优模型 ────────────────────────
    ckpt_path = os.path.join(OUT_DIR, 'best_model.pt')
    if not os.path.exists(ckpt_path):
        print(f"❌ 找不到模型文件：{ckpt_path}")
        print("   请先运行 train.py 训练对应配置")
        return

    print(f"\n加载模型权重：{ckpt_path}")
    model = PoliceClassifier(
        n_coarse              = n_coarse,
        n_fine                = n_fine,
        use_attention_pooling = cfg['use_attention_pooling'],
        use_hmtl              = cfg['use_hmtl'],
        lora_rank             = LORA_RANK,
    ).to(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    # 只加载保存的部分权重（LoRA+分类头）
    missing, unexpected = model.load_state_dict(ckpt['model_state'], strict=False)
    print(f"  训练时最优 Epoch：{ckpt['epoch']}")
    print(f"  验证集粗类F1：{ckpt['val_coarse_f1']:.4f}")
    print(f"  验证集细类F1：{ckpt['val_fine_f1']:.4f}")

    # ── 4. 推理 ────────────────────────────────
    print("\n在测试集上推理...")
    results = run_inference(model, test_loader, device, cfg, fine2coarse)

    # ── 5. 文字报告 ────────────────────────────
    print("\n生成评估报告...")
    summary = print_and_save_report(results, id2coarse, id2fine)

    # ── 6. 可视化 ──────────────────────────────
    print("\n生成可视化图表...")
    plot_coarse_confusion(results, id2coarse)
    plot_fine_confusion(results, id2fine)
    plot_coarse_f1_bar(results, id2coarse)
    plot_fine_f1_bar(results, id2fine)
    plot_tsne(results, id2coarse)
    plot_attention_heatmap(results, tokenizer, test_loader, id2coarse, id2fine)

    print(f"\n🎉 评估完成！所有文件保存至：{VIS_DIR}")
    print(f"  01_coarse_confusion_matrix.png  ← 粗类混淆矩阵")
    print(f"  02_fine_confusion_matrix_worst15.png ← 细类混淆矩阵")
    print(f"  03_coarse_f1_bar.png            ← 粗类F1柱状图")
    print(f"  04_fine_f1_bar.png              ← 细类F1柱状图")
    print(f"  05_tsne_features.png            ← t-SNE特征聚类图")
    print(f"  06_attention_heatmap.png        ← 注意力热力图")
    print(f"  eval_report.txt                 ← 文字评估报告")
    print(f"  summary.json                    ← 汇总数值（消融表格用）")

    return summary


if __name__ == '__main__':
    evaluate()