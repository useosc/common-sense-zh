# 04 — 训练配方

## 1. 实测（RTX 4050 Laptop 6GB，100.7M 参数）

| batch | 显存峰值 | 速度 | 结论 |
|---|---|---|---|
| 4 | 3.2 GB | 6.2k tok/s | 安全但慢 |
| **8** | **4.9 GB** | **12.7k tok/s** | **采用** |
| 12 | 6.6 GB | 5.1k tok/s | 溢出到共享内存，慢 2.5 倍，禁用 |

## 2. 关键超参

| 项 | 值 | 理由 |
|---|---|---|
| tokens/step | 16 384（bs 8 × accum 4 × 512） | 6GB 下 batch 上限，用累积补足 |
| lr | 8e-4 cosine → 8e-5 | 100M 比 25M 略低；warmup 400 |
| weight decay | 0.1 | AdamW 惯例 |
| betas | (0.9, 0.95) | LM 训练惯例 |
| clip | 1.0 | 稳定性 |
| precision | bf16 autocast | Ada 架构，无需 loss scaler |
| steps | 16 000 | ≈262M tokens（2.6 tokens/参数） |
| eval | 每 1000 步，24 个确定性验证 batch | 与上一项目一致，可比较 |

## 3. 时间预算

```
262M tokens / 12 700 tok/s ≈ 5.7 小时
```

对照模型（base_100m）用同一配置，数据换成未过滤网页、同样 262M tokens，
总训练时间约 12 小时。

## 4. 与上一项目的一致/差异

一致：模型结构、初始化、优化器、评估方式、日志格式，便于横向比较。
差异：词表重新训练（中文单语，压缩率更高）、上下文仍是 512、batch 更小。

## 5. 失败模式与应对

| 现象 | 原因 | 处理 |
|---|---|---|
| OOM at eval | eval batch 与 train 相同，但 attention 峰值 | 降 eval batch 到 4 |
| loss 抖动 | 常识集重复导致分布尖峰 | 提高 warmup、降 lr |
| loss 不降 | 数据 tokenizer 不匹配 | 检查 meta.json 的 vocab/eos |

## 6. AutoDL 扩展

`scripts/autodl_train.sh` 用 A100 40GB、bs 16 × accum 4、20 亿 tokens 的配置；
预计 8–12 小时，成本约 ¥10–20/小时（以 AutoDL 实时价格为准）。
