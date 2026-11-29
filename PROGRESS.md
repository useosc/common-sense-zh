# PROGRESS — 中文常识模型

## 2026-11-29 00:00 | P0 | 立项与基准
- 定义：常识 = 中国 15 岁（九年义务教育毕业）普通人应知，≥80% 成年人会。
- 频率分层：T0×6, T1×3, T2/T3×2, F2×2, F1×1。只做稠密。
- 100M 实测：bs 8 占 4.9GB / 12.7k tok/s；bs 12 溢出（6.6GB, 慢 2.5×）。

## 2026-11-29 00:05 | P1 | 合成常识
- facts.py 150 条事实 → 模板扩写 747 篇 / 1.66 万字符（T0 207/T1 400/T2 63/T3 77）。

## 2026-11-29 00:15 | P1 | 弱监督分类器
- 5 个 SkyPile 分片（6.2GB）挖 40k 正例 / 40k 负例；char 1-2gram TFIDF(100k)+LR，
  验证集 98.0%（弱标签口径）。旧 1-3gram/200k 太慢（14.7s/2048 篇）。

## 2026-11-29 00:35 | P1 | 网页过滤完成
- 扫描 1,851,350 篇 → 保留 356,012 篇 / 2.555 亿字符（keep 19.2%），估计 1.6 亿 tokens。

## 2026-11-29 01:00 | P1 | 语料与 tokenizer
- common：454,628 篇 / 3.315 亿字符 → 203.3M tokens（tokens_train 201.2M）。
- base：418,074 篇 / 3.2 亿字符 → 见 tokenized_base/meta.json。
- 32k 中文 BPE（100M 字符训练），中文压缩 ~1.63 字符/token，bytes/token 4.72。

## 2026-11-29 01:40 | P2 | 训练启动
- common_100m：100.68M 参数，12k 步 × 16,384 tokens ≈ 197M tokens，约 5 小时。
- 数据加载去掉 pin_memory 后从 6.3k 提升到 ~11.4k tokens/s。
- 链路：common 训练→探针/BPB→base 训练→探针/BPB→画图→TRAIN_DONE。

## NEXT
1. 监控 common 训练；完成后立即跑 mc_probe 和 evaluate。
2. base 训练完成后对比探针准确率与 BPB，写 05-evaluation 结果与 08 结论。
3. 生成样例人工检查；更新 README/PLAN；推送 GitHub。

## 2026-11-29 01:50 | P2 | ����ѵ���������޸���
- �״����� GPU ���� 5.86GB�������� 49%��ֻ�� 5-6k tok/s��������������Դ棩��
- ȥ�� DataLoader �� pin_memory �󵥲� 11k tok/s����������� checkpoints��
- ��Լ 9k tok/s��197M tokens Ԥ�� 6 Сʱ����·������ common �� base��


## 2026-11-29 12:45 | P3-P5 | 训练与评测完成
- common：9,660 步（6h 预算上限）/ 158M tokens，best@9000，val 4.27 / BPB 1.305。
- base：12,000 步 / 197M tokens，val 3.68 / BPB 1.160（网页验证集）。
- 探针：common 44.7% vs base 31.8%（+12.9pp）；未见过题目 43.8% vs 31.2%。
- 交叉 BPB：common 在网页集 1.396；base 在常识集 1.341。
- 结论：常识过滤有效但通用性下降；见 docs/08-results.md。
