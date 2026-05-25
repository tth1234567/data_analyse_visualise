"""
警情文本分类 —— Dataset 与 DataLoader
被 train.py、baseline_bert.py 等训练脚本调用，不单独运行。
依赖安装：pip install torch transformers pandas
"""

import os
import json
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

# ─────────────────────────────────────────────
# 路径配置（与其他文件保持一致）
# ─────────────────────────────────────────────
ROOT     = r"C:\Users\Lenovo\Desktop\data_analyse_visualise"
DATA_DIR = os.path.join(ROOT, "data")


# ─────────────────────────────────────────────
# Dataset 类
# ─────────────────────────────────────────────
class PoliceDataset(Dataset):
    """
    读取预处理后的 CSV，按需 tokenize，返回模型所需张量。

    每个样本返回一个字典：
        input_ids      : [seq_len]  文本 token ID 序列
        attention_mask : [seq_len]  有效位置为1，padding 位置为0
        coarse_label   : int        粗类标签 ID
        fine_label     : int        细类标签 ID
    """

    def __init__(self, csv_path: str, tokenizer, max_length: int = 128):
        """
        Args:
            csv_path   : train.csv / val.csv / test.csv 的路径
            tokenizer  : HuggingFace tokenizer 对象
            max_length : 最大序列长度，超过则截断，不足则 padding
                         根据文本长度分析（均值约50字），128 完全够用
        """
        self.tokenizer  = tokenizer
        self.max_length = max_length

        df = pd.read_csv(csv_path, encoding='utf-8-sig')
        df['bjlbmc'] = df['bjlbmc'].str.strip()
        df['bjlxmc'] = df['bjlxmc'].str.strip()

        # 过滤空文本（防御性检查）
        df = df[df['text_clean'].notna() & (df['text_clean'].str.len() > 0)]
        df = df.reset_index(drop=True)

        self.texts        = df['text_clean'].tolist()
        self.coarse_labels = df['coarse_id'].tolist()
        self.fine_labels   = df['fine_id'].tolist()

        print(f"  加载 {csv_path.split(os.sep)[-1]}：{len(self.texts)} 条样本")

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])

        # tokenize：自动 padding 到 max_length，超长截断
        encoding = self.tokenizer(
            text,
            max_length      = self.max_length,
            padding         = 'max_length',   # 统一补齐，DataLoader 不需要再 collate
            truncation      = True,
            return_tensors  = 'pt',           # 返回 PyTorch 张量
        )

        return {
            'input_ids'     : encoding['input_ids'].squeeze(0),       # [128]
            'attention_mask': encoding['attention_mask'].squeeze(0),   # [128]
            'coarse_label'  : torch.tensor(self.coarse_labels[idx], dtype=torch.long),
            'fine_label'    : torch.tensor(self.fine_labels[idx],   dtype=torch.long),
        }


# ─────────────────────────────────────────────
# DataLoader 工厂函数
# ─────────────────────────────────────────────
def build_dataloaders(
    tokenizer,
    data_dir   : str  = DATA_DIR,
    batch_size : int  = 16,
    max_length : int  = 128,
    num_workers: int  = 0,    # Windows 下必须为 0，否则多进程会出错
):
    """
    一次性构建训练/验证/测试三个 DataLoader。

    Args:
        tokenizer  : HuggingFace tokenizer 对象（由调用方传入）
        data_dir   : 存放 train/val/test.csv 的目录
        batch_size : 批次大小，建议 16（8GB 显存友好）
        max_length : 序列最大长度
        num_workers: Windows 必须为 0

    Returns:
        train_loader, val_loader, test_loader
    """
    print("正在构建 DataLoader...")

    train_dataset = PoliceDataset(
        os.path.join(data_dir, 'train.csv'), tokenizer, max_length
    )
    val_dataset = PoliceDataset(
        os.path.join(data_dir, 'val.csv'),   tokenizer, max_length
    )
    test_dataset = PoliceDataset(
        os.path.join(data_dir, 'test.csv'),  tokenizer, max_length
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size  = batch_size,
        shuffle     = True,    # 训练集每 epoch 打乱顺序
        num_workers = num_workers,
        pin_memory  = True,    # 加速 CPU→GPU 数据传输
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size  = batch_size,
        shuffle     = False,   # 验证/测试集不打乱
        num_workers = num_workers,
        pin_memory  = True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size  = batch_size,
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = True,
    )

    print(f"  训练批次数：{len(train_loader)}")
    print(f"  验证批次数：{len(val_loader)}")
    print(f"  测试批次数：{len(test_loader)}")

    return train_loader, val_loader, test_loader


# ─────────────────────────────────────────────
# 加载标签映射（训练和推理都需要）
# ─────────────────────────────────────────────
def load_label_map(data_dir: str = DATA_DIR) -> dict:
    """
    读取 label_map.json，返回四个映射字典：
        coarse2id, id2coarse, fine2id, id2fine
    """
    path = os.path.join(data_dir, 'label_map.json')
    with open(path, 'r', encoding='utf-8') as f:
        label_map = json.load(f)

    # JSON 的 key 都是字符串，id2coarse/id2fine 需要转成 int key
    label_map['id2coarse'] = {int(k): v for k, v in label_map['id2coarse'].items()}
    label_map['id2fine']   = {int(k): v for k, v in label_map['id2fine'].items()}

    n_coarse = len(label_map['coarse2id'])
    n_fine   = len(label_map['fine2id'])
    print(f"  标签映射加载完成：粗类 {n_coarse} 类，细类 {n_fine} 类")

    return label_map


# ─────────────────────────────────────────────
# 快速验证（直接运行此文件时执行）
# ─────────────────────────────────────────────
if __name__ == '__main__':
    import os
    os.environ['HF_ENDPOINT']           = 'https://hf-mirror.com'
    MODEL_CACHE = os.path.join(ROOT, 'model_cache')
    os.makedirs(MODEL_CACHE, exist_ok=True)
    os.environ['HF_HOME']               = MODEL_CACHE
    os.environ['HUGGINGFACE_HUB_CACHE'] = MODEL_CACHE

    print("=" * 50)
    print("  Dataset 快速验证")
    print("=" * 50)

    # 用 Qwen2.5-0.5B 的 tokenizer 测试
    MODEL_NAME = 'Qwen/Qwen2.5-0.5B'
    print(f"\n加载 tokenizer：{MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
    )

    # Qwen2.5 没有默认 pad_token，需要手动设置
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 加载标签映射
    label_map = load_label_map()

    # 构建 DataLoader
    train_loader, val_loader, test_loader = build_dataloaders(tokenizer)

    # 取一个 batch 验证形状
    print("\n验证第一个 batch 的张量形状：")
    batch = next(iter(train_loader))
    for key, val in batch.items():
        print(f"  {key:<20}: shape={val.shape}, dtype={val.dtype}")

    # 打印一条样本的解码内容（验证 tokenize 是否正确）
    print("\n解码第一条样本验证：")
    sample_ids = batch['input_ids'][0]
    decoded = tokenizer.decode(sample_ids, skip_special_tokens=True)
    print(f"  粗类标签 ID：{batch['coarse_label'][0].item()}")
    print(f"  细类标签 ID：{batch['fine_label'][0].item()}")
    print(f"  解码文本（前80字）：{decoded[:80]}")

    print("\n✅ Dataset 验证通过")