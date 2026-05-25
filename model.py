"""
警情文本分类 —— 模型定义
包含：Qwen2.5-0.5B + LoRA + 注意力池化（可选）+ HMTL双分类头（可选）

通过参数控制消融实验变体：
    V1: use_attention_pooling=False, use_hmtl=False
    V2: use_attention_pooling=False, use_hmtl=True
    V3: use_attention_pooling=True,  use_hmtl=True
    Final: 同V3，Focal Loss在train.py里控制

依赖安装：pip install torch transformers peft
"""

import os

# ⚠️ 必须在所有 HuggingFace 相关 import 之前设置，否则不生效
ROOT        = r"C:\Users\Lenovo\Desktop\data_analyse_visualise"
MODEL_CACHE = os.path.join(ROOT, 'model_cache')
os.makedirs(os.path.join(MODEL_CACHE, 'hub'), exist_ok=True)
os.environ['HF_ENDPOINT']           = 'https://hf-mirror.com'
os.environ['HF_HOME']               = MODEL_CACHE
os.environ['HUGGINGFACE_HUB_CACHE'] = os.path.join(MODEL_CACHE, 'hub')

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from peft import LoraConfig, get_peft_model, TaskType

# ─────────────────────────────────────────────
# 模型配置
# ─────────────────────────────────────────────
MODEL_NAME = 'Qwen/Qwen2.5-0.5B'


# ─────────────────────────────────────────────
# 模块1：1D 注意力池化
# ─────────────────────────────────────────────
class AttentionPooling(nn.Module):
    """
    对 Qwen2.5 输出的完整序列做加权平均池化。

    原理：
        输入序列形状 [batch, seq_len, hidden_size]
        用一个线性层给每个位置打分（scalar），经 softmax 得注意力权重，
        对序列做加权求和，得到 [batch, hidden_size] 的全局表示。

    相比直接取末位 token：
        模型能自己学习哪些位置（关键词）对分类更重要，
        而不是强制依赖最后一个 token 聚合所有信息。
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        # 打分网络：hidden_size → 1（每个位置一个标量分数）
        self.score = nn.Sequential(
            nn.Linear(hidden_size, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def forward(self, hidden_states, attention_mask):
        """
        Args:
            hidden_states  : [batch, seq_len, hidden_size]  编码器输出
            attention_mask : [batch, seq_len]                有效位置为1

        Returns:
            pooled : [batch, hidden_size]  加权后的全局语义向量
        """
        # 计算每个位置的原始分数 [batch, seq_len, 1]
        scores = self.score(hidden_states)

        # 把 padding 位置的分数设为极小值，softmax 后权重趋近于0
        mask = attention_mask.unsqueeze(-1).float()          # [batch, seq_len, 1]
        scores = scores.masked_fill(mask == 0, -1e9)

        # softmax 归一化得注意力权重 [batch, seq_len, 1]
        weights = torch.softmax(scores, dim=1)

        # 加权求和 [batch, hidden_size]
        pooled = (weights * hidden_states).sum(dim=1)

        return pooled


# ─────────────────────────────────────────────
# 主模型
# ─────────────────────────────────────────────
class PoliceClassifier(nn.Module):
    """
    警情分类模型：Qwen2.5-0.5B + LoRA + 可选注意力池化 + 可选HMTL双头

    Args:
        n_coarse              : 粗类数量（默认11）
        n_fine                : 细类数量（默认60）
        use_attention_pooling : True→注意力池化，False→取末位token
        use_hmtl              : True→双分类头同时训练，False→只训练细类单头
        lora_rank             : LoRA 的秩，越大效果越好但显存越多（默认8）
        lora_alpha            : LoRA 缩放系数（默认16，通常为rank的2倍）
        lora_dropout          : LoRA 层的 dropout（默认0.05）
        hidden_dropout        : 分类头前的 dropout（默认0.1，防止过拟合）
    """

    def __init__(
        self,
        n_coarse              : int   = 11,
        n_fine                : int   = 60,
        use_attention_pooling : bool  = True,
        use_hmtl              : bool  = True,
        lora_rank             : int   = 8,
        lora_alpha            : int   = 16,
        lora_dropout          : float = 0.05,
        hidden_dropout        : float = 0.1,
    ):
        super().__init__()

        self.use_attention_pooling = use_attention_pooling
        self.use_hmtl              = use_hmtl

        # ── 1. 加载 Qwen2.5-0.5B 基座 ────────────────
        print(f"  加载基座模型：{MODEL_NAME}")
        self.backbone = AutoModel.from_pretrained(
            MODEL_NAME,
            trust_remote_code = True,
        )
        hidden_size = self.backbone.config.hidden_size  # Qwen2.5-0.5B = 896

        # ── 2. 注入 LoRA ──────────────────────────────
        # target_modules：对 Q、K、V、输出投影矩阵插入 LoRA 旁路
        # 这四个矩阵是 Transformer 自注意力的核心，是微调的关键位置
        lora_config = LoraConfig(
            task_type      = TaskType.FEATURE_EXTRACTION,
            r              = lora_rank,
            lora_alpha     = lora_alpha,
            lora_dropout   = lora_dropout,
            target_modules = ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
            bias           = 'none',
        )
        self.backbone = get_peft_model(self.backbone, lora_config)

        # 打印可训练参数量（验证 LoRA 生效）
        trainable, total = self._count_parameters()
        print(f"  可训练参数：{trainable:,} / 总参数：{total:,} "
              f"({trainable / total * 100:.2f}%)")

        # ── 3. 注意力池化（可选）─────────────────────
        if use_attention_pooling:
            self.attn_pool = AttentionPooling(hidden_size)

        # ── 4. 分类头 ─────────────────────────────────
        self.dropout = nn.Dropout(hidden_dropout)

        # 细类头：所有变体都有
        self.fine_head = nn.Linear(hidden_size, n_fine)

        # 粗类头：仅 HMTL 变体有
        if use_hmtl:
            self.coarse_head = nn.Linear(hidden_size, n_coarse)

    def forward(self, input_ids, attention_mask):
        """
        前向传播

        Args:
            input_ids      : [batch, seq_len]
            attention_mask : [batch, seq_len]

        Returns:
            coarse_logits : [batch, n_coarse]  粗类得分（use_hmtl=False时为None）
            fine_logits   : [batch, n_fine]    细类得分
        """
        # ── Step1：Qwen2.5 编码 ───────────────────────
        outputs = self.backbone(
            input_ids      = input_ids,
            attention_mask = attention_mask,
        )
        # hidden_states: [batch, seq_len, hidden_size]
        hidden_states = outputs.last_hidden_state

        # ── Step2：池化得到全局向量 ───────────────────
        if self.use_attention_pooling:
            # 注意力加权池化 → [batch, hidden_size]
            pooled = self.attn_pool(hidden_states, attention_mask)
        else:
            # 取序列最后一个有效 token 的隐藏状态
            # Qwen2.5 是 decoder-only，最后一个token聚合了全局信息
            seq_lengths = attention_mask.sum(dim=1) - 1  # 每条序列的最后有效位置
            pooled = hidden_states[
                torch.arange(hidden_states.size(0), device=hidden_states.device),
                seq_lengths
            ]  # [batch, hidden_size]

        # ── Step3：dropout + 分类头 ───────────────────
        pooled = self.dropout(pooled)

        fine_logits   = self.fine_head(pooled)    # [batch, n_fine]

        coarse_logits = None
        if self.use_hmtl:
            coarse_logits = self.coarse_head(pooled)  # [batch, n_coarse]

        return coarse_logits, fine_logits

    def _count_parameters(self):
        """统计可训练参数量和总参数量"""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in self.parameters())
        return trainable, total

    def get_attention_weights(self, input_ids, attention_mask):
        """
        提取注意力权重，用于绘制注意力热力图（报告可视化）
        仅在 use_attention_pooling=True 时有效

        Returns:
            weights : [batch, seq_len]  每个位置的注意力权重
        """
        assert self.use_attention_pooling, \
            "use_attention_pooling=False 时无注意力权重可提取"

        self.eval()
        with torch.no_grad():
            outputs     = self.backbone(input_ids=input_ids,
                                        attention_mask=attention_mask)
            hidden      = outputs.last_hidden_state         # [batch, seq_len, hidden]
            scores      = self.attn_pool.score(hidden)      # [batch, seq_len, 1]
            mask        = attention_mask.unsqueeze(-1).float()
            scores      = scores.masked_fill(mask == 0, -1e9)
            weights     = torch.softmax(scores, dim=1)      # [batch, seq_len, 1]

        return weights.squeeze(-1)   # [batch, seq_len]


# ─────────────────────────────────────────────
# 模型工厂函数（train.py 调用这个）
# ─────────────────────────────────────────────
def build_model(
    n_coarse              : int  = 11,
    n_fine                : int  = 60,
    use_attention_pooling : bool = True,
    use_hmtl              : bool = True,
    lora_rank             : int  = 8,
) -> PoliceClassifier:
    """
    构建模型并移到 GPU（如果可用）

    Returns:
        model  : PoliceClassifier 实例
        device : 'cuda' 或 'cpu'
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备：{device}")
    if device.type == 'cuda':
        print(f"  GPU：{torch.cuda.get_device_name(0)}")
        print(f"  显存：{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    print("\n正在构建模型...")
    model = PoliceClassifier(
        n_coarse              = n_coarse,
        n_fine                = n_fine,
        use_attention_pooling = use_attention_pooling,
        use_hmtl              = use_hmtl,
        lora_rank             = lora_rank,
    ).to(device)

    return model, device


# ─────────────────────────────────────────────
# 快速验证（直接运行此文件时执行）
# ─────────────────────────────────────────────
if __name__ == '__main__':
    from dataset import load_label_map

    print("=" * 50)
    print("  模型结构验证")
    print("=" * 50)

    # 加载标签数量
    label_map = load_label_map()
    n_coarse  = len(label_map['coarse2id'])
    n_fine    = len(label_map['fine2id'])

    # 验证 V3（完整方案）
    model, device = build_model(
        n_coarse              = n_coarse,
        n_fine                = n_fine,
        use_attention_pooling = True,
        use_hmtl              = True,
        lora_rank             = 8,
    )

    # 构造假数据验证前向传播
    print("\n验证前向传播（随机输入）...")
    dummy_ids  = torch.randint(0, 1000, (4, 128)).to(device)
    dummy_mask = torch.ones(4, 128, dtype=torch.long).to(device)

    model.eval()
    with torch.no_grad():
        coarse_logits, fine_logits = model(dummy_ids, dummy_mask)

    print(f"  粗类输出形状：{coarse_logits.shape}")   # [4, 11]
    print(f"  细类输出形状：{fine_logits.shape}")     # [4, 60]

    # 验证显存占用
    if device.type == 'cuda':
        used = torch.cuda.memory_allocated() / 1e9
        print(f"\n当前显存占用：{used:.2f} GB")

    print("\n✅ 模型验证通过")