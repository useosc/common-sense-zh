# 中文常识模型（common-sense-zh）

目标：只训练"大多数中国人都知道的常识"，用更小的参数拿到可用能力，为后续机器人端 /
边缘部署做准备。工程包含数据定义、数据构建、常识分类器、100M 稠密模型和对照实验。

**常识定义**：一个中国 15 岁（九年义务教育毕业）的普通人应该知道的知识，操作化为
"≥80% 的成年人能答对"。排除专业/行业知识（编程、金融工具、光刻机、临床研究等）。

## 与"通用网页模型"的区别

| | 通用网页模型 | 本项目 |
|---|---|---|
| 语料 | 全量网页 | 教材知识点 + 生活常识 + 过滤后的网页 |
| 分布 | 新闻/技术/商业为主 | 日常高频知识被重复采样 |
| 目标 | 什么都懂一点 | 只懂常识，专业能力靠后续微调 |

频率假设：现实中"中午吃什么"每天都会出现，但公共互联网上很少见；因此 T0 日常层
重复 6 次、T1 校园层重复 3 次（见 [PLAN.md](PLAN.md)）。

## 进度

| 阶段 | 状态 |
|---|---|
| 常识事实库（T0-T3，约 150 条 × 模板） | 完成 |
| 弱监督种子 + 常识分类器（98% 验证集） | 完成 |
| 网页过滤（5 个 SkyPile 分片，185 万篇 → 35.6 万篇） | 完成 |
| 32k 中文 tokenizer | 完成 |
| 100M 常识模型 + 未过滤网页对照组 | **完成** |
| 85 题常识探针 + 交叉 BPB 评测 | **完成** |

## 结果（同结构、同 tokenizer、同超参）

| 指标 | 常识模型 | 未过滤网页模型 |
|---|---|---|
| 常识探针（85 题 4 选 1） | **44.7%** | 31.8% |
| 常识验证集 BPB | **1.305** | 1.341 |
| 网页验证集 BPB | 1.396 | **1.160** |
| 训练 tokens | 158M | 197M |

常识过滤让探针准确率 +12.9 个百分点（"未见过"的题上也 +12.5），代价是通用网页 BPB
上升 0.24。详见 [docs/08-results.md](docs/08-results.md)。

## 目录

```
data/scripts/   事实库、合成、种子挖掘、分类器、过滤、组料、打包
classifier/     常识 vs 专业文本分类器
tokenizer/      32k 中文 BPE
model/ train/   与上一项目相同的纯 PyTorch 实现（100M 配置）
eval/           BPB 评估 + 85 题多选题探针
docs/           定义、数据、模型、评测、频率假设、决策日志
```

## 怎么看效果

**方式一：本地对比网页（推荐）**

```bash
pip install flask
python app.py
# 打开 http://127.0.0.1:7860 ，左上角切换“常识模型 / 未过滤网页模型”
```

两边输入同一个开头，直接对比输出；页面会显示 tok/s（本机 GPU 约 50–70 tok/s）。

**方式二：命令行**

```bash
python eval/chat.py --ckpt checkpoints/common_100m/best.pt          # 交互式
python eval/chat.py --ckpt checkpoints/common_100m/best.pt --prompts eval/prompts.jsonl --out /tmp/a.txt
```

**方式三：看已有结果（不用运行模型）**

- `docs/09-hands-on.md`：10 个输入下两个模型的左右对照输出
- `eval/results/mc_common.json` / `mc_base.json`：85 题探针逐题对错
- `eval/results/common.json` / `base.json`：验证集 loss/BPB
- `docs/assets/loss_curves.png`：两条训练曲线

## 快速开始

```bash
pip install -r requirements.txt
python data/scripts/synth.py
python data/scripts/build_seed.py
python data/scripts/train_classifier.py
python data/scripts/filter_web_parallel.py
python data/scripts/build_corpus.py --mode common
python tokenizer/train_zh_tokenizer.py
python data/scripts/pack_corpus.py
python train/train.py --config configs/common_100m.toml
python eval/mc_probe.py --ckpt checkpoints/common_100m/best.pt --tag common
```

## 许可

代码 MIT；数据来源见 docs/02-data.md（SkyPile 为 Skywork 社区许可，仅本地训练、不随仓库分发）。
