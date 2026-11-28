# 03 — 模型：100M 稠密结构推导与 6GB 可行性

## 1. 配置

| 项 | 值 |
|---|---|
| 结构 | Llama 风格：Pre-RMSNorm + SwiGLU + RoPE + GQA + tied embedding |
| d_model | 768 |
| 层数 | 12 |
| 查询头 / KV 头 | 12 / 4（head_dim 64） |
| FFN 宽度 | 2048（8/3 × 768 ≈ 2048，SwiGLU 惯例） |
| 词表 | 32 768 |
| 上下文 | 512 |
| 参数量 | **100.7M**（tied embedding） |

参数公式（与上一项目相同）：

```
embedding   = V*d                     = 32768*768          = 25.17M
attention   = 2*d^2 + 2*d*(kv*dh)     = 2*768^2 + 2*768*256 = 1.573M
ffn(SwiGLU) = 3*d*h                   = 3*768*2048        = 4.719M
per layer   = 6.292M
12 layers   = 75.50M
+ embedding 25.17M（tied，lm_head 共享） = 100.67M
+ norm 参数（每层 2*768 + 最终 768 ≈ 0.019M）
```

## 2. 为什么从 25M 提到 100M

- 上一项目 25M 模型在 492M tokens 上 val 4.10；容量是瓶颈（loss 仍在下降但趋缓）。
- 常识任务需要记住的事实条目远多于 25M 的容量：即使只记 10 万条事实，每条 2-3 个
  参数化"槽位"，也需要 ~10-20M 参数专门用于记忆，加上语言能力，100M 是合理下界。
- 100M 仍是"单卡可训"的上限区间：再大（300M+）在 6GB 上需要梯度检查点和很小的
  batch，训练时间不可接受。

## 3. 6GB 显存账（训练）

```
weights bf16           100.7M * 2B  = 0.20 GB
fp32 master + Adam m,v 100.7M * 12B = 1.21 GB
gradients fp32         100.7M * 4B  = 0.40 GB
activations (bs 8 x 512 x 12 layers, SDPA) ≈ 0.8-1.2 GB
CUDA context/workspace ≈ 0.5 GB
合计                   ≈ 3.1-3.5 GB
```

6 GB 有约 2.5 GB 余量，因此 batch 8 可行；batch 12-16 需要实测，若溢出到共享内存
会像上一项目 bs=24 那样慢 3 倍，所以配置里先用 8 × accum 4。

## 4. 吞吐与 token 预算

- 6GB 4050 上 100M 模型预计 5–8k tokens/s（上一项目 25M 为 17–29k）。
- 16k steps × 16 384 tokens = **262M tokens**，约 10–14 小时。
- 262M / 100M ≈ 2.6 tokens/参数，低于 Chinchilla 20，属于"先行版"：
  目的是验证数据管线与常识假设，不是刷 loss。
- AutoDL 上扩到 20 亿 tokens（20 tokens/参数）的脚本在 `scripts/autodl_train.sh`（待补）。

## 5. 与上一项目的差异

| | 25M（上一项目） | 100M（本项目） |
|---|---|---|
| 用途 | 中英双语通用 | 中文常识 |
| 词表 | 32k 中英 BPE | 32k 中文 BPE（重新训练） |
| 数据 | 50:50 网页 | 常识分层 + 过滤网页 |
| 评测 | BPB + 生成 | BPB + 85 题探针 + 对照组 |

## 6. 已知风险

- 100M 在 6GB 上可能因显存碎片 OOM，届时降 batch 到 6 或开梯度检查点（代码已支持
  `torch.utils.checkpoint` 的开关，默认关闭）。
- 常识数据量不足时，模型会记住模板句式而不是知识；需要靠过滤网页提供真实语境。
