#!/usr/bin/env bash
# AutoDL / rented-GPU training script for the 100M common-sense model.
#
# Assumes: 1x A100 40GB (or 4090 24GB), CUDA 12.x, Python 3.10+, repo cloned.
# Usage:
#   bash scripts/autodl_train.sh /root/autodl-tmp/common-sense-zh 2e9
#
# Data must be prepared first (same pipeline as local):
#   python data/scripts/synth.py
#   python data/scripts/build_seed.py && python data/scripts/train_classifier.py
#   python data/scripts/filter_web_parallel.py
#   python data/scripts/build_corpus.py --mode common
#   python tokenizer/train_zh_tokenizer.py
#   python data/scripts/pack_corpus.py --out data/tokenized_common
set -euo pipefail

REPO=${1:-$(pwd)}
TOKENS=${2:-2000000000}
cd "$REPO"
export PYTHONIOENCODING=utf-8

pip install -q -r requirements.txt

# tokens -> steps at 32 768 tokens/step (bs 16 x accum 4 x 512)
STEPS=$(( TOKENS / 32768 ))

cat > configs/autodl_100m.toml <<EOF
[model]
arch = "dense"
vocab_size = 32768
d_model = 768
n_layers = 12
n_heads = 12
n_kv_heads = 4
ffn_hidden = 2048
max_seq_len = 512
tie_embeddings = true
rope_theta = 10000.0

[train]
data_dir = "data/tokenized_common"
out_dir = "checkpoints/common_100m_autodl"
batch_size = 16
grad_accum = 4
lr = 0.0006
min_lr = 0.00006
warmup_steps = 2000
max_steps = ${STEPS}
weight_decay = 0.1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0
eval_interval = 2000
eval_batches = 64
log_interval = 50
save_interval = 4000
seed = 2026
EOF

python train/train.py --config configs/autodl_100m.toml
python eval/mc_probe.py --ckpt checkpoints/common_100m_autodl/best.pt --tag common_autodl
python eval/evaluate.py --ckpt checkpoints/common_100m_autodl/best.pt --tag common_autodl
