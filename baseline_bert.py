# ⚠️ 环境变量必须最先设置
import os
ROOT        = r"C:\Users\Lenovo\Desktop\data_analyse_visualise"
MODEL_CACHE = os.path.join(ROOT, 'model_cache')
os.environ['HF_ENDPOINT']           = 'https://hf-mirror.com'
os.environ['HF_HOME']               = MODEL_CACHE
os.environ['HUGGINGFACE_HUB_CACHE'] = os.path.join(MODEL_CACHE, 'hub')

"""
警情文本分类 —— BERT Baseline（B2）
chinese-roberta-wwm-ext + 独立双分类头（单任务，无HMTL）
粗类和细类各训练一个独立分类器

运行：python baseline_bert.py
依赖：pip install torch transformers scikit-learn
"""

import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from matplotlib import rcParams
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import (
    f1_score, classification_report,
    confusion_matrix, accuracy_score
)

rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

DATA_DIR   = os.path.join(ROOT, 'data')
OUT_DIR    = os.path.join(ROOT, 'outputs', 'B2_BERT')
os.makedirs(OUT_DIR, exist_ok=True)

BERT_MODEL  = os.path.join(MODEL_CACHE, 'hub', 'chinese-roberta-wwm-ext')
BATCH_SIZE  = 16
MAX_LENGTH  = 128
MAX_EPOCHS  = 30
PATIENCE    = 8
LR          = 2e-5
WEIGHT_DECAY= 0.01


# ─────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────
class BertDataset(Dataset):
    def __init__(self, csv_path, tokenizer, label_col):
        df = pd.read_csv(csv_path, encoding='utf-8-sig')
        df = df[df['text_clean'].notna() & (df['text_clean'].str.len() > 0)]
        self.texts  = df['text_clean'].tolist()
        self.labels = df[label_col].tolist()
        self.tokenizer  = tokenizer
        self.max_length = MAX_LENGTH

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            str(self.texts[idx]),
            max_length     = self.max_length,
            padding        = 'max_length',
            truncation     = True,
            return_tensors = 'pt',
        )
        return {
            'input_ids'     : enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'label'         : torch.tensor(self.labels[idx], dtype=torch.long),
        }


# ─────────────────────────────────────────────
# 模型：BERT + 单分类头
# ─────────────────────────────────────────────
class BertClassifier(nn.Module):
    """
    标准 BERT 分类器：取 [CLS] token 向量接线性分类头
    chinese-roberta-wwm-ext 隐藏层维度为 768
    """
    def __init__(self, n_classes, dropout=0.1):
        super().__init__()
        self.bert    = AutoModel.from_pretrained(
            BERT_MODEL,
            cache_dir=os.path.join(MODEL_CACHE, 'hub'),
        )
        hidden_size  = self.bert.config.hidden_size   # 768
        self.dropout = nn.Dropout(dropout)
        self.head    = nn.Linear(hidden_size, n_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids,
                            attention_mask=attention_mask)
        # 取 [CLS] token 的输出（第0个位置）
        cls_output = outputs.last_hidden_state[:, 0, :]  # [batch, 768]
        cls_output = self.dropout(cls_output)
        logits     = self.head(cls_output)               # [batch, n_classes]
        return logits


# ─────────────────────────────────────────────
# 训练单个分类器
# ─────────────────────────────────────────────
def train_one_classifier(
    label_col, n_classes, id2label, task_name, device
):
    """
    训练粗类或细类的独立 BERT 分类器

    Args:
        label_col  : 'coarse_id' 或 'fine_id'
        n_classes  : 类别数
        id2label   : id→类别名映射
        task_name  : '粗类' 或 '细类'
        device     : cuda/cpu
    """
    print(f"\n{'─'*45}")
    print(f"  训练 {task_name} 分类器（{n_classes}类）")
    print(f"{'─'*45}")

    tokenizer = AutoTokenizer.from_pretrained(
        BERT_MODEL,
        cache_dir=os.path.join(MODEL_CACHE, 'hub'),
    )

    # DataLoader
    train_ds = BertDataset(os.path.join(DATA_DIR, 'train.csv'),
                           tokenizer, label_col)
    val_ds   = BertDataset(os.path.join(DATA_DIR, 'val.csv'),
                           tokenizer, label_col)
    test_ds  = BertDataset(os.path.join(DATA_DIR, 'test.csv'),
                           tokenizer, label_col)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE,
                              shuffle=False, num_workers=0, pin_memory=True)

    # 模型
    model     = BertClassifier(n_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW(model.parameters(), lr=LR,
                      weight_decay=WEIGHT_DECAY)
    scheduler = OneCycleLR(
        optimizer,
        max_lr          = LR,
        steps_per_epoch = len(train_loader),
        epochs          = MAX_EPOCHS,
        pct_start       = 0.1,
    )

    history       = {'train_loss': [], 'val_loss': [],
                     'train_f1': [], 'val_f1': []}
    best_val_f1   = 0.0
    best_epoch    = 0
    patience_cnt  = 0
    best_state    = None

    print(f"{'Epoch':>6} {'TrainLoss':>10} {'ValLoss':>9} "
          f"{'ValF1':>9} {'耗时':>7}")
    print("-" * 48)

    for epoch in range(1, MAX_EPOCHS + 1):
        t0 = time.time()

        # 训练
        model.train()
        train_loss = 0.0
        train_preds, train_gts = [], []

        for batch in train_loader:
            ids   = batch['input_ids'].to(device)
            mask  = batch['attention_mask'].to(device)
            lbls  = batch['label'].to(device)

            optimizer.zero_grad()
            logits = model(ids, mask)
            loss   = criterion(logits, lbls)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()
            train_preds.extend(logits.argmax(1).cpu().numpy())
            train_gts.extend(lbls.cpu().numpy())

        avg_train_loss = train_loss / len(train_loader)
        train_f1 = f1_score(train_gts, train_preds,
                            average='weighted', zero_division=0)

        # 验证
        model.eval()
        val_loss = 0.0
        val_preds, val_gts = [], []
        with torch.no_grad():
            for batch in val_loader:
                ids   = batch['input_ids'].to(device)
                mask  = batch['attention_mask'].to(device)
                lbls  = batch['label'].to(device)
                logits = model(ids, mask)
                val_loss += criterion(logits, lbls).item()
                val_preds.extend(logits.argmax(1).cpu().numpy())
                val_gts.extend(lbls.cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)
        val_f1 = f1_score(val_gts, val_preds,
                          average='weighted', zero_division=0)
        elapsed = time.time() - t0

        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['train_f1'].append(train_f1)
        history['val_f1'].append(val_f1)

        print(f"{epoch:>6} {avg_train_loss:>10.4f} {avg_val_loss:>9.4f} "
              f"{val_f1:>9.4f} {elapsed:>5.1f}s")

        if val_f1 > best_val_f1:
            best_val_f1  = val_f1
            best_epoch   = epoch
            patience_cnt = 0
            best_state   = {k: v.cpu().clone()
                            for k, v in model.state_dict().items()}
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"\n  Early stopping！最优 Epoch={best_epoch}，"
                      f"val F1={best_val_f1:.4f}")
                break

    # 加载最优权重，在测试集上评估
    model.load_state_dict(best_state)
    model.eval()
    test_preds, test_gts = [], []
    with torch.no_grad():
        for batch in test_loader:
            ids   = batch['input_ids'].to(device)
            mask  = batch['attention_mask'].to(device)
            lbls  = batch['label'].to(device)
            logits = model(ids, mask)
            test_preds.extend(logits.argmax(1).cpu().numpy())
            test_gts.extend(lbls.cpu().numpy())

    return {
        'test_gt':   np.array(test_gts),
        'test_pred': np.array(test_preds),
        'history':   history,
        'best_epoch':best_epoch,
        'best_val_f1': best_val_f1,
    }


# ─────────────────────────────────────────────
# 可视化
# ─────────────────────────────────────────────
def plot_curves(history, task_name, filename_prefix):
    epochs = range(1, len(history['train_loss']) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Loss
    axes[0].plot(epochs, history['train_loss'], 'o-', color='#2E86AB',
                 label='训练Loss', linewidth=2, markersize=4)
    axes[0].plot(epochs, history['val_loss'],   's-', color='#C73E1D',
                 label='验证Loss', linewidth=2, markersize=4)
    axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss')
    axes[0].set_title(f'[B2_BERT] {task_name} Loss 曲线', fontweight='bold')
    axes[0].legend(); axes[0].grid(alpha=0.3, linestyle='--')
    axes[0].spines[['top', 'right']].set_visible(False)

    # F1
    axes[1].plot(epochs, history['train_f1'], 'o-', color='#2E86AB',
                 label='训练F1', linewidth=2, markersize=4)
    axes[1].plot(epochs, history['val_f1'],   's-', color='#44BBA4',
                 label='验证F1', linewidth=2, markersize=4)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('Weighted F1')
    axes[1].set_title(f'[B2_BERT] {task_name} F1 曲线', fontweight='bold')
    axes[1].legend(); axes[1].grid(alpha=0.3, linestyle='--')
    axes[1].spines[['top', 'right']].set_visible(False)

    fig.tight_layout()
    path = os.path.join(OUT_DIR, f'{filename_prefix}_curves.png')
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✅ 已保存：{filename_prefix}_curves.png")


def plot_confusion(gt, pred, label_names, title, filename):
    cm = confusion_matrix(gt, pred)
    fig, ax = plt.subplots(
        figsize=(max(8, len(label_names)), max(6, len(label_names) * 0.8))
    )
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=label_names, yticklabels=label_names,
                ax=ax, linewidths=0.5, linecolor='#eeeeee',
                cbar_kws={'shrink': 0.7})
    ax.set_xlabel('预测标签', fontsize=11)
    ax.set_ylabel('真实标签', fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.tick_params(axis='x', rotation=30, labelsize=8)
    ax.tick_params(axis='y', rotation=0,  labelsize=8)
    fig.tight_layout()
    path = os.path.join(OUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✅ 已保存：{filename}")


# ─────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  B2 Baseline：chinese-roberta-wwm-ext + 单任务分类头")
    print("=" * 55)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备：{device}")

    # 加载标签映射
    with open(os.path.join(DATA_DIR, 'label_map.json'), encoding='utf-8') as f:
        label_map = json.load(f)
    id2coarse = {int(k): v for k, v in label_map['id2coarse'].items()}
    id2fine   = {int(k): v for k, v in label_map['id2fine'].items()}
    n_coarse  = len(id2coarse)
    n_fine    = len(id2fine)

    # 训练粗类分类器
    coarse_result = train_one_classifier(
        'coarse_id', n_coarse, id2coarse, '粗类', device
    )

    # 训练细类分类器
    fine_result = train_one_classifier(
        'fine_id', n_fine, id2fine, '细类', device
    )

    # 汇总指标
    coarse_gt   = coarse_result['test_gt']
    coarse_pred = coarse_result['test_pred']
    fine_gt     = fine_result['test_gt']
    fine_pred   = fine_result['test_pred']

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

    # 只取测试集中实际出现的类别
    coarse_labels_in_test = sorted(set(coarse_gt.tolist()) | set(coarse_pred.tolist()))
    fine_labels_in_test   = sorted(set(fine_gt.tolist())   | set(fine_pred.tolist()))

    report_text = f"""
{'='*55}
  [B2_BERT] 测试集评估报告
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

    with open(os.path.join(OUT_DIR, 'eval_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report_text)

    summary = {
        'config':             'B2_BERT',
        'coarse_accuracy':    round(coarse_acc, 4),
        'coarse_weighted_f1': round(coarse_weighted_f1, 4),
        'coarse_macro_f1':    round(coarse_macro_f1, 4),
        'fine_accuracy':      round(fine_acc, 4),
        'fine_weighted_f1':   round(fine_weighted_f1, 4),
        'fine_macro_f1':      round(fine_macro_f1, 4),
    }
    with open(os.path.join(OUT_DIR, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 可视化
    print("\n生成可视化图表...")
    plot_curves(coarse_result['history'], '粗类', 'coarse')
    plot_curves(fine_result['history'],   '细类', 'fine')

    coarse_names = [id2coarse[i] for i in coarse_labels_in_test]
    plot_confusion(
        coarse_gt, coarse_pred, coarse_names,
        '[B2_BERT] 粗类混淆矩阵（测试集）',
        'coarse_confusion_matrix.png'
    )

    print(f"\n🎉 B2 Baseline 完成！输出至：{OUT_DIR}")
    print(f"  eval_report.txt")
    print(f"  summary.json")
    print(f"  coarse_curves.png / fine_curves.png")
    print(f"  coarse_confusion_matrix.png")


if __name__ == '__main__':
    main()