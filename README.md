# 警情文本智能分类系统

> 基于 Qwen2.5-0.5B + LoRA + 层次化多任务学习的警情文本分类研究
> 
> 📦 项目地址：[https://github.com/tth1234567/data_analyse_visualise](https://github.com/tth1234567/data_analyse_visualise)

---

## 项目简介

本项目针对真实警情接警记录文本，构建了一套**粗类+细类双层分类系统**。数据集共 924 条警情记录，涵盖 11 个粗类、60 个细类。

采用 **Qwen2.5-0.5B + LoRA 微调 + 注意力池化 + HMTL 多任务学习**架构，在小样本、长尾分布的挑战性场景下实现了较高的分类精度。

---

## 核心方法

| 组件 | 方案 |
|---|---|
| 预训练基座 | Qwen2.5-0.5B（阿里巴巴，2024） |
| 微调策略 | LoRA（rank=8，可训练参数仅 0.22%） |
| 特征提取 | 1D 注意力加权池化 |
| 分类架构 | HMTL 层次化多任务学习（粗类头 + 细类头） |
| 损失函数 | 标签平滑交叉熵（ε=0.1） |

---

## 消融实验结果

| 实验 | 方法 | 粗类 F1 | 细类 F1 |
|---|---|---|---|
| B1 | TF-IDF + SVM | 0.7347 | 0.7267 |
| B2 | BERT-wwm + 单任务 | 0.7835 | 0.7081 |
| V1 | Qwen2.5 + LoRA + 单任务 | 0.6874 | 0.6715 |
| V2 | Qwen2.5 + LoRA + HMTL | 0.8038 | 0.7183 |
| **V3（最优）** | **Qwen2.5 + LoRA + 注意力池化 + HMTL** | **0.7883** | **0.7374** |
| V4 | V3 + Focal Loss | 0.7420 | 0.6923 |

> 所有指标均为测试集 Weighted F1，最优结果加粗显示。

---

## 项目结构

```
data_analyse_visualise/
│
├── data/                      # 数据目录
│   ├── bjsj.xlsx              # 原始数据
│   ├── train.csv              # 训练集（740条）
│   ├── val.csv                # 验证集（92条）
│   ├── test.csv               # 测试集（92条）
│   └── label_map.json         # 标签映射
│
├── outputs/                   # 实验输出
│   ├── B1_SVM/                # 传统机器学习结果
│   ├── B2_BERT/               # BERT baseline结果
│   ├── V1/ ~ V3/              # 消融实验结果
│   └── Final/                 # Focal Loss对比实验
│
├── preprocess.py              # 数据预处理
├── visualize_data.py          # 数据分布可视化
├── dataset.py                 # Dataset & DataLoader
├── model.py                   # 模型定义
├── train.py                   # 训练脚本
├── evaluate.py                # 评估脚本
├── baseline_ml.py             # TF-IDF + SVM baseline
└── baseline_bert.py           # BERT baseline
```

---

## 快速开始

### 环境安装

```bash
pip install torch transformers peft pandas openpyxl
pip install jieba scikit-learn matplotlib seaborn wordcloud
```

### 运行流程

```bash
# 1. 数据预处理
python preprocess.py

# 2. 数据可视化
python visualize_data.py

# 3. 传统机器学习 baseline
python baseline_ml.py

# 4. BERT baseline
python baseline_bert.py

# 5. 训练消融实验（修改顶部 CONFIG 变量切换 V1/V2/V3/Final）
python train.py

# 6. 测试集评估（修改顶部 CONFIG 变量）
python evaluate.py
```

### 切换实验配置

修改 `train.py` 和 `evaluate.py` 顶部的 `CONFIG` 变量：

```python
CONFIG = 'V3'   # 可选：'V1' / 'V2' / 'V3' / 'Final'
```

---

## 环境要求

| 组件 | 版本 |
|---|---|
| Python | 3.8+ |
| PyTorch | 2.0+ |
| CUDA | 11.8+（推荐 GPU 训练） |
| 显存 | ≥ 6GB（建议 8GB） |

> 实验环境：NVIDIA RTX 4060 Laptop（8GB 显存），训练时间约 30-45 分钟/实验。

---

## 引用

```
Qwen Team. Qwen2.5 Technical Report. arXiv:2412.15115, 2024.

Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.

Liu et al. Multi-Task Deep Neural Networks for Natural Language Understanding. ACL 2019.

Cui et al. Pre-Training with Whole Word Masking for Chinese BERT.
IEEE/ACM TASLP, 2021.
```

---

## 课程信息

《大数据分析技术与可视化》课程实验  
计算机科学与技术专业
