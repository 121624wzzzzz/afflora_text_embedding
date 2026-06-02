# afflora_embedding_exp

## 项目概述

Embedding 模型的参数高效微调实验，核心是 **AffLoRA**——在冻结的 LLM-based Embedding 模型的**输入 token 嵌入层**上施加低秩仿射变换（而非标准 LoRA 作用在注意力投影层）。

核心公式：`x → x + scale · U(Dropout(D(x))) + bias`，其中 D∈ℝ^(hidden×rank)，U∈ℝ^(rank×hidden)，零初始化使训练从恒等映射开始。

## 目录结构

```
emb/                                     ← 模型存放目录
├── Qwen3-Embedding-0.6B/               ← 基础模型（0.6B）
├── Qwen3-Embedding-4B/                 ← 基础模型（4B）
├── Qwen3-Embedding-8B/                 ← 基础模型（8B）
└── afflora_embedding_exp/              ← 实验项目（本目录）
    ├── src/embedding_afflora.py        ← 核心：AffLoRA 模块定义
    ├── scripts/
    │   ├── train_embedding_afflora.py  ← 主训练脚本（STS 检索任务）
    │   ├── train_embedding_retrieval.py ← 另一个训练脚本
    │   ├── run_*.sh                    ← 各种 bash 启动脚本
    │   └── summarize_results.py        ← 结果汇总
    ├── configs/
    │   └── embedding_afflora.yaml      ← 主配置文件
    ├── outputs/                        ← STS 任务输出
    ├── outputs_retrieval/              ← 检索任务输出（主要实验结果）
    ├── logs/                           ← 训练日志
    └── docs/summary.{json,md}          ← 实验结果汇总
```

## Conda 环境

```bash
conda activate torch24
# Python 路径: /home/wz/anaconda3/envs/torch24/bin/python
```

关键依赖：`torch`, `transformers`, `datasets`, `peft`, `safetensors`, `scipy`, `pyyaml`

## 实验变体

| 变体 | 说明 |
|------|------|
| `frozen_base` | 零样本，不训练任何参数 |
| `hidden_lora` | 标准 LoRA，作用于注意力层 (q/k/v/o_proj) |
| `afflora` | AffLoRA，作用于输入 embedding 层 |
| `afflora_hidden_lora` | 两者组合 |

## 实验结果要点

- frozen_base (0.6B): Spearman ~0.692
- full_finetune (0.6B): ~0.773
- hidden_lora best (8B): ~0.813 (r=32)
- afflora best (4B): ~0.809 (r=256)
- afflora best (8B): ~0.803 (r=128)

AffLoRA 仅训练 0.005-0.04% 参数即可接近/超过 hidden_lora 的表现。
