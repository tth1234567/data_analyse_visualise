# ⚠️ 环境变量必须最先设置
import os
ROOT        = r"C:\Users\Lenovo\Desktop\data_analyse_visualise"
MODEL_CACHE = os.path.join(ROOT, 'model_cache')
os.environ['HF_ENDPOINT']           = 'https://hf-mirror.com'
os.environ['HF_HOME']               = MODEL_CACHE
os.environ['HUGGINGFACE_HUB_CACHE'] = os.path.join(MODEL_CACHE, 'hub')

"""
警情文本分类 —— 训练脚本
修改顶部 CONFIG 变量切换实验：
    'V1' : Qwen2.5+LoRA，末位token，单任务（只训练细类头）
    'V2' : Qwen2.5+LoRA，末位token，HMTL双头
    'V3' : Qwen2.5+LoRA，注意力池化，HMTL双头
    'Final': 同V3 + Focal Loss
"""

# ─────────────────────────────────────────────
# ★ 在这里切换实验配置 ★
# ─────────────────────────────────────────────
CONFIG = 'Final'   # 可选：'V1' / 'V2' / 'V3' / 'Final'

# ─────────────────────────────────────────────
# 超参数（一般不需要改）
# ─────────────────────────────────────────────
BATCH_SIZE    = 16
MAX_LENGTH    = 128
MAX_EPOCHS    = 50
PATIENCE      = 10       # early stopping：验证F1连续N轮不提升则停止
LORA_RANK     = 8
LR_BACKBONE   = 2e-4    # LoRA层学习率
LR_HEAD       = 1e-3    # 分类头学习率
WEIGHT_DECAY  = 0.01
LABEL_SMOOTH  = 0.1     # 标签平滑系数
FOCAL_GAMMA   = 2.0     # Focal Loss的gamma（仅Final配置使用）
COARSE_WEIGHT = 0.6     # 联合损失中粗类权重
FINE_WEIGHT   = 0.4     # 联合损失中细类权重

DATA_DIR  = os.path.join(ROOT, 'data')
OUT_DIR   = os.path.join(ROOT, 'outputs', CONFIG)
os.makedirs(OUT_DIR, exist_ok=True)

import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')   # 非交互模式，避免Windows弹窗
import matplotlib.pyplot as plt
from matplotlib import rcParams
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from transformers import AutoTokenizer
from sklearn.metrics import f1_score, classification_report
from dataset import build_dataloaders, load_label_map
from model import PoliceClassifier

rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
rcParams['axes.unicode_minus'] = False

# ─────────────────────────────────────────────
# 配置映射
# ─────────────────────────────────────────────
CONFIG_MAP = {
    'V1':    dict(use_attention_pooling=False, use_hmtl=False, use_focal=False),
    'V2':    dict(use_attention_pooling=False, use_hmtl=True,  use_focal=False),
    'V3':    dict(use_attention_pooling=True,  use_hmtl=True,  use_focal=False),
    'Final': dict(use_attention_pooling=True,  use_hmtl=True,  use_focal=True),
}


# ─────────────────────────────────────────────
# 损失函数
# ─────────────────────────────────────────────
class LabelSmoothingCE(nn.Module):
    """带标签平滑的交叉熵，防止模型对高频类过度自信"""
    def __init__(self, n_classes, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        self.n_classes = n_classes

    def forward(self, logits, targets):
        # 构造平滑标签：真实类 1-ε，其他类 ε/(C-1)
        with torch.no_grad():
            smooth_label = torch.full(
                (logits.size(0), self.n_classes),
                self.smoothing / (self.n_classes - 1),
                device=logits.device
            )
            smooth_label.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        log_prob = F.log_softmax(logits, dim=1)
        loss = -(smooth_label * log_prob).sum(dim=1).mean()
        return loss


class FocalLoss(nn.Module):
    """
    Focal Loss：对难分类样本（少数类）加大惩罚权重
    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    γ越大，难样本权重越高；γ=0退化为普通交叉熵
    """
    def __init__(self, n_classes, gamma=2.0, smoothing=0.1):
        super().__init__()
        self.gamma     = gamma
        self.smoothing = smoothing
        self.n_classes = n_classes

    def forward(self, logits, targets):
        # 先做标签平滑
        with torch.no_grad():
            smooth_label = torch.full(
                (logits.size(0), self.n_classes),
                self.smoothing / (self.n_classes - 1),
                device=logits.device
            )
            smooth_label.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)

        prob     = F.softmax(logits, dim=1)
        log_prob = F.log_softmax(logits, dim=1)

        # 取真实类的预测概率
        p_t = prob.gather(1, targets.unsqueeze(1)).squeeze(1)  # [batch]

        # Focal 权重：预测越自信(p_t越大)，权重越小
        focal_weight = (1 - p_t) ** self.gamma

        # 加权损失
        loss = -(smooth_label * log_prob).sum(dim=1)           # [batch]
        loss = (focal_weight * loss).mean()
        return loss


# ─────────────────────────────────────────────
# 评估函数
# ─────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader, coarse_criterion, fine_criterion,
             device, use_hmtl, fine2coarse):
    """
    在验证集或测试集上评估模型

    fine2coarse: dict，细类id→粗类id的映射
                 V1（单任务）用细类预测推导粗类
    """
    model.eval()
    total_loss    = 0.0
    all_coarse_gt, all_coarse_pred = [], []
    all_fine_gt,   all_fine_pred   = [], []

    for batch in loader:
        input_ids      = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        coarse_labels  = batch['coarse_label'].to(device)
        fine_labels    = batch['fine_label'].to(device)

        coarse_logits, fine_logits = model(input_ids, attention_mask)

        # 计算损失
        fine_loss = fine_criterion(fine_logits, fine_labels)
        if use_hmtl and coarse_logits is not None:
            coarse_loss = coarse_criterion(coarse_logits, coarse_labels)
            loss = COARSE_WEIGHT * coarse_loss + FINE_WEIGHT * fine_loss
        else:
            loss = fine_loss
        total_loss += loss.item()

        # 预测
        fine_pred = fine_logits.argmax(dim=1).cpu().numpy()

        if use_hmtl and coarse_logits is not None:
            coarse_pred = coarse_logits.argmax(dim=1).cpu().numpy()
        else:
            # V1：用细类预测映射到粗类
            coarse_pred = np.array([fine2coarse.get(p, 0) for p in fine_pred])

        all_fine_gt.extend(fine_labels.cpu().numpy())
        all_fine_pred.extend(fine_pred)
        all_coarse_gt.extend(coarse_labels.cpu().numpy())
        all_coarse_pred.extend(coarse_pred)

    avg_loss     = total_loss / len(loader)
    coarse_f1    = f1_score(all_coarse_gt, all_coarse_pred,
                            average='weighted', zero_division=0)
    fine_f1      = f1_score(all_fine_gt, all_fine_pred,
                            average='weighted', zero_division=0)
    coarse_macro = f1_score(all_coarse_gt, all_coarse_pred,
                            average='macro', zero_division=0)
    fine_macro   = f1_score(all_fine_gt, all_fine_pred,
                            average='macro', zero_division=0)

    return {
        'loss':         avg_loss,
        'coarse_f1':    coarse_f1,
        'fine_f1':      fine_f1,
        'coarse_macro': coarse_macro,
        'fine_macro':   fine_macro,
        'coarse_gt':    all_coarse_gt,
        'coarse_pred':  all_coarse_pred,
        'fine_gt':      all_fine_gt,
        'fine_pred':    all_fine_pred,
    }


# ─────────────────────────────────────────────
# 可视化：Loss 和 F1 曲线
# ─────────────────────────────────────────────
def plot_curves(history, out_dir, config_name):
    epochs = range(1, len(history['train_loss']) + 1)

    # ── Loss 曲线 ──────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, history['train_loss'], 'o-', color='#2E86AB',
            label='训练Loss', linewidth=2, markersize=4)
    ax.plot(epochs, history['val_loss'],   's-', color='#C73E1D',
            label='验证Loss', linewidth=2, markersize=4)

    # 标注最低验证Loss的位置
    best_epoch = int(np.argmin(history['val_loss'])) + 1
    best_val   = min(history['val_loss'])
    ax.axvline(best_epoch, color='#C73E1D', linestyle='--', alpha=0.5)
    ax.annotate(f'最优 Epoch {best_epoch}\nLoss={best_val:.4f}',
                xy=(best_epoch, best_val),
                xytext=(best_epoch + 0.5, best_val + 0.05),
                fontsize=9, color='#C73E1D')

    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Loss',  fontsize=12)
    ax.set_title(f'[{config_name}] 训练 / 验证 Loss 曲线', fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(alpha=0.3, linestyle='--')
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'loss_curve.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✅ Loss 曲线已保存")

    # ── F1 曲线 ───────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, key, title in zip(
        axes,
        ['coarse_f1', 'fine_f1'],
        ['粗类 Weighted F1', '细类 Weighted F1']
    ):
        ax.plot(epochs, history[f'train_{key}'], 'o-', color='#2E86AB',
                label='训练集', linewidth=2, markersize=4)
        ax.plot(epochs, history[f'val_{key}'],   's-', color='#44BBA4',
                label='验证集', linewidth=2, markersize=4)

        best_ep  = int(np.argmax(history[f'val_{key}'])) + 1
        best_val = max(history[f'val_{key}'])
        ax.axvline(best_ep, color='#44BBA4', linestyle='--', alpha=0.5)
        ax.annotate(f'最优 Epoch {best_ep}\nF1={best_val:.4f}',
                    xy=(best_ep, best_val),
                    xytext=(best_ep + 0.3, best_val - 0.05),
                    fontsize=9, color='#44BBA4')

        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel('Weighted F1', fontsize=11)
        ax.set_title(f'[{config_name}] {title}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=0.3, linestyle='--')

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'f1_curve.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✅ F1 曲线已保存")


# ─────────────────────────────────────────────
# 主训练函数
# ─────────────────────────────────────────────
def train():
    cfg = CONFIG_MAP[CONFIG]
    print("=" * 55)
    print(f"  实验配置：{CONFIG}")
    print(f"  注意力池化：{cfg['use_attention_pooling']}")
    print(f"  HMTL双头：  {cfg['use_hmtl']}")
    print(f"  Focal Loss：{cfg['use_focal']}")
    print("=" * 55)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ── 1. 标签映射 ────────────────────────────
    label_map   = load_label_map(DATA_DIR)
    n_coarse    = len(label_map['coarse2id'])
    n_fine      = len(label_map['fine2id'])

    # 构建细类→粗类的映射（V1单任务用）
    import pandas as pd
    df_clean   = pd.read_csv(os.path.join(DATA_DIR, 'data_clean.csv'),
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

    train_loader, val_loader, _ = build_dataloaders(
        tokenizer, DATA_DIR, BATCH_SIZE, MAX_LENGTH
    )

    # ── 3. 模型 ────────────────────────────────
    print("\n构建模型...")
    model = PoliceClassifier(
        n_coarse              = n_coarse,
        n_fine                = n_fine,
        use_attention_pooling = cfg['use_attention_pooling'],
        use_hmtl              = cfg['use_hmtl'],
        lora_rank             = LORA_RANK,
    ).to(device)

    # ── 4. 损失函数 ────────────────────────────
    if cfg['use_focal']:
        coarse_criterion = FocalLoss(n_coarse, FOCAL_GAMMA, LABEL_SMOOTH)
        fine_criterion   = FocalLoss(n_fine,   FOCAL_GAMMA, LABEL_SMOOTH)
        print("  损失函数：Focal Loss")
    else:
        coarse_criterion = LabelSmoothingCE(n_coarse, LABEL_SMOOTH)
        fine_criterion   = LabelSmoothingCE(n_fine,   LABEL_SMOOTH)
        print("  损失函数：Label Smoothing Cross Entropy")

    # ── 5. 优化器（差分学习率）────────────────
    # LoRA 参数用较小学习率，分类头用较大学习率
    lora_params = [p for n, p in model.named_parameters()
                   if 'lora' in n.lower() and p.requires_grad]
    head_params = [p for n, p in model.named_parameters()
                   if 'lora' not in n.lower() and p.requires_grad]

    optimizer = AdamW([
        {'params': lora_params, 'lr': LR_BACKBONE, 'weight_decay': WEIGHT_DECAY},
        {'params': head_params, 'lr': LR_HEAD,     'weight_decay': WEIGHT_DECAY},
    ])

    # OneCycleLR：先线性升温再余弦退火，比固定学习率收敛更好
    scheduler = OneCycleLR(
        optimizer,
        max_lr         = [LR_BACKBONE, LR_HEAD],
        steps_per_epoch= len(train_loader),
        epochs         = MAX_EPOCHS,
        pct_start      = 0.1,   # 前10% steps做warmup
    )

    # ── 6. 训练循环 ────────────────────────────
    history = {
        'train_loss': [], 'val_loss': [],
        'train_coarse_f1': [], 'val_coarse_f1': [],
        'train_fine_f1':   [], 'val_fine_f1':   [],
    }

    best_val_f1   = 0.0
    best_epoch    = 0
    patience_cnt  = 0
    best_ckpt     = os.path.join(OUT_DIR, 'best_model.pt')

    print(f"\n开始训练（最多 {MAX_EPOCHS} 轮，patience={PATIENCE}）\n")
    print(f"{'Epoch':>6} {'TrainLoss':>10} {'ValLoss':>9} "
          f"{'粗F1(val)':>10} {'细F1(val)':>10} {'耗时':>8}")
    print("-" * 60)

    for epoch in range(1, MAX_EPOCHS + 1):
        t0 = time.time()

        # ── 训练一个 epoch ──────────────────────
        model.train()
        train_loss = 0.0
        train_coarse_preds, train_coarse_gts = [], []
        train_fine_preds,   train_fine_gts   = [], []

        for batch in train_loader:
            input_ids      = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            coarse_labels  = batch['coarse_label'].to(device)
            fine_labels    = batch['fine_label'].to(device)

            optimizer.zero_grad()
            coarse_logits, fine_logits = model(input_ids, attention_mask)

            fine_loss = fine_criterion(fine_logits, fine_labels)
            if cfg['use_hmtl'] and coarse_logits is not None:
                coarse_loss = coarse_criterion(coarse_logits, coarse_labels)
                loss = COARSE_WEIGHT * coarse_loss + FINE_WEIGHT * fine_loss
            else:
                loss = fine_loss

            loss.backward()
            # 梯度裁剪，防止梯度爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()

            fine_pred = fine_logits.argmax(dim=1).cpu().numpy()
            if cfg['use_hmtl'] and coarse_logits is not None:
                coarse_pred = coarse_logits.argmax(dim=1).cpu().numpy()
            else:
                coarse_pred = np.array([fine2coarse.get(p, 0) for p in fine_pred])

            train_fine_preds.extend(fine_pred)
            train_fine_gts.extend(fine_labels.cpu().numpy())
            train_coarse_preds.extend(coarse_pred)
            train_coarse_gts.extend(coarse_labels.cpu().numpy())

        avg_train_loss  = train_loss / len(train_loader)
        train_coarse_f1 = f1_score(train_coarse_gts, train_coarse_preds,
                                   average='weighted', zero_division=0)
        train_fine_f1   = f1_score(train_fine_gts, train_fine_preds,
                                   average='weighted', zero_division=0)

        # ── 验证 ────────────────────────────────
        val_metrics = evaluate(model, val_loader, coarse_criterion,
                               fine_criterion, device,
                               cfg['use_hmtl'], fine2coarse)

        elapsed = time.time() - t0

        # 记录历史
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(val_metrics['loss'])
        history['train_coarse_f1'].append(train_coarse_f1)
        history['val_coarse_f1'].append(val_metrics['coarse_f1'])
        history['train_fine_f1'].append(train_fine_f1)
        history['val_fine_f1'].append(val_metrics['fine_f1'])

        print(f"{epoch:>6} {avg_train_loss:>10.4f} {val_metrics['loss']:>9.4f} "
              f"{val_metrics['coarse_f1']:>10.4f} {val_metrics['fine_f1']:>10.4f} "
              f"{elapsed:>6.1f}s")

        # ── Early Stopping & 保存最优模型 ────────
        # 用粗类和细类F1的平均值作为判断标准
        val_avg_f1 = (val_metrics['coarse_f1'] + val_metrics['fine_f1']) / 2

        if val_avg_f1 > best_val_f1:
            best_val_f1  = val_avg_f1
            best_epoch   = epoch
            patience_cnt = 0
            # 只保存可训练参数（LoRA权重+分类头），节省磁盘空间
            torch.save({
                'epoch':        epoch,
                'model_state':  {k: v for k, v in model.state_dict().items()
                                 if any(x in k for x in ['lora', 'head', 'attn_pool'])},
                'val_coarse_f1': val_metrics['coarse_f1'],
                'val_fine_f1':   val_metrics['fine_f1'],
                'config':        CONFIG,
            }, best_ckpt)
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                print(f"\n  Early stopping 触发！最优 Epoch={best_epoch}，"
                      f"val avg F1={best_val_f1:.4f}")
                break

    # ── 7. 训练结束，保存曲线图 ────────────────
    print(f"\n训练完成！最优 Epoch={best_epoch}，val avg F1={best_val_f1:.4f}")
    print("\n保存可视化曲线...")
    plot_curves(history, OUT_DIR, CONFIG)

    # 保存训练历史数据（evaluate.py 会用到）
    with open(os.path.join(OUT_DIR, 'history.json'), 'w') as f:
        json.dump(history, f, indent=2)
    print(f"  ✅ history.json 已保存")

    print(f"\n所有输出已保存至：{OUT_DIR}")
    print(f"  best_model.pt   ← 最优模型权重")
    print(f"  loss_curve.png  ← Loss 曲线")
    print(f"  f1_curve.png    ← F1 曲线")
    print(f"  history.json    ← 训练历史数据")


if __name__ == '__main__':
    train()