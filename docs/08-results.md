# 08 — 结果：常识模型 vs 未过滤网页模型

## 1. 两个模型（同结构、同 tokenizer、同超参）

| | common（常识） | base（未过滤网页） |
|---|---|---|
| 参数 | 100.68M | 100.68M |
| 数据 | 常识分层 + 过滤网页 | 同量未过滤网页 |
| steps | 9 660（6 小时预算上限） | 12 000 |
| tokens | ~158M | ~197M |
| 自己的验证集 loss | 4.27 | 3.68 |

common 因 6 小时时间预算少跑了约 20% 的 token，这一点对 common 不利，后面的对比是
**保守估计**。

## 2. 主结果

| 指标 | common | base | 差值 |
|---|---|---|---|
| 常识探针（85 题，4 选 1） | **44.7%** | 31.8% | **+12.9 pp** |
| 其中：答案在合成事实里出现过（69 题） | 44.9% | 31.9% | +13.0 |
| 其中：未出现（16 题） | 43.8% | 31.3% | +12.5 |
| BPB：常识验证集 | **1.305** | 1.341 | -0.036 |
| BPB：网页验证集 | 1.396 | **1.160** | +0.236 |

（4 选 1 随机基线 25%。）

## 3. 解读

1. **常识过滤显著提升常识探针**：+12.9 个百分点，且在"没在合成事实里出现过"的
   16 道题上同样 +12.5 pp。说明增益不是背答案，而是模型对常识题的语言/事实先验
   更强（16 题样本小，置信区间宽，但方向一致）。
2. **代价是通用网页能力下降**：网页 BPB 从 1.160 退到 1.396（+20%），符合"专精
   换通用"的预期。对目标场景（机器人只懂常识）这是可接受的。
3. **在常识验证集上 common 也更好**（1.305 vs 1.341），尽管它少训练了 20% 的
   token。
4. **两个模型的 BPB 不能跨语料直接比**：常识集与网页集难度不同，只能同语料对比。

## 4. 生成样例（同 prompt，贪心/低温）

- common：「中国的首都是中国。」——事实错误，但句式完整、中文流畅。
- base：「一天有两次，每次都有几次。所以，在《阿扎尔日报》……」——更接近网页噪声，
  话题漂移明显。

100M / 1.5 亿 tokens 的模型无法可靠记忆事实；探针 44.7% 也远未达到"好用"。但两个
模型唯一的差别是数据，12.9 pp 的差距说明**"常识数据"这个方向是有效的**，下一步是
扩大 token 预算和模型容量。

## 5. 结论

- 假设成立的部分：过滤出常识数据，能让小模型在常识题上明显更强，且不需要更大参数。
- 假设未验证的部分：高频重复（T0×6 等）是否单独有贡献，需要消融实验；本轮只验证了
  "常识过滤 vs 不过滤"。
- 现实限制：分类器是弱监督的，只学到"通俗文风"；45% 的探针准确率说明 100M 模型
  的常识能力仍很有限，距离"机器人常识底座"还有数量级差距。

## 6. 复现

```bash
python eval/mc_probe.py --ckpt checkpoints/common_100m/best.pt --tag common
python eval/mc_probe.py --ckpt checkpoints/base_100m/best.pt   --tag base
python eval/analyze_probe.py --tag common
python eval/evaluate.py --ckpt checkpoints/common_100m/best.pt --tag common --data-dir data/tokenized_common
python eval/evaluate.py --ckpt checkpoints/base_100m/best.pt   --tag base   --data-dir data/tokenized_base
python eval/evaluate.py --ckpt checkpoints/common_100m/best.pt --tag common_on_base --data-dir data/tokenized_base
python eval/evaluate.py --ckpt checkpoints/base_100m/best.pt   --tag base_on_common --data-dir data/tokenized_common
```
