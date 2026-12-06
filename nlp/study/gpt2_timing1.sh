#!/bin/bash
# GPT-2 124M step time on one GPU (10 micro-steps of 12 x 1024 tokens): LayerNorm, BW Cholesky, BW ns_chol.
# Submit from the repo root: sbatch -J gpt2_timing1 nlp/study/gpt2_timing1.sh
#SBATCH --account=network_research_swarch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --output=%x_%j.out
#SBATCH --time=1:00:00
source "${HOME}/.bashrc"; source activate env_python39
cd "${SLURM_SUBMIT_DIR}"; export PYTHONPATH="${PYTHONPATH:-}:${HOME}/batch_whitening"
OUT=nlp/study/gpt2_logs/timing-gpt2-current.out
: > "$OUT"
# Is the fast path (with the side stream) taken at GPT-2 size?
(cd nlp/nano_gpt && python - <<'EOF') >> "$OUT" 2>&1
import torch
from model import GPT, GPTConfig
for whiten in ("cholesky", "ns_chol"):
    cfg = GPTConfig(block_size=1024, vocab_size=50304, n_layer=1, n_head=12, n_embd=768, dropout=0.0, bias=False,
                    normalization_type="full_bw", bw_renorm=True, bw_renorm_stats="batch", bw_group_size=768,
                    batch_center_mode="running_mean", bw_warmup="none", bw_fix_factor=0.4, bw_momentum=0.3,
                    bw_whiten=whiten, bw_ns_iters=10, bw_post_norm="ln_noaffine")
    m = GPT(cfg).cuda()
    x = torch.randint(0, 50304, (2, 1024), device="cuda")
    for _ in range(2):
        m(x, x)[1].backward()
    caches = [mod.renorm_cache for mod in m.modules() if getattr(mod, "renorm_cache", None) is not None]
    print(whiten, "fast path:", all("event" in c for c in caches), "| deferred NS:", all("ns_job" in c for c in caches))
EOF
BW="--normalization_type=full_bw --batch_center_mode=running_mean --bw_group_size=768 --bw_renorm=True --bw_renorm_stats=batch --bw_warmup=none --bw_fix_factor=0.4 --bw_momentum=0.3 --bw_layers=6"
COMMON="--config_name=gpt2 --gradient_accumulation_steps=10 --max_iters=80 --lr_decay_iters=5000 --warmup_iters=300 --eval_interval=100000 --eval_iters=2 --log_interval=1 --wandb_log=False"
for run in "ln|--normalization_type=layer_norm" "bw-cholesky|$BW --bw_whiten=cholesky" "bw-ns_chol|$BW --bw_whiten=ns_chol --bw_ns_iters=10"; do
  name=${run%%|*}; args=${run#*|}
  python -u nlp/nano_gpt/train.py $COMMON --out_dir=/tmp/out-gpt2-timing-$name $args > /tmp/gpt2-timing-$name.out 2>&1
  python - "$name" /tmp/gpt2-timing-$name.out >> "$OUT" <<'EOF'
import re, statistics, sys
t = [float(m[2]) for m in re.finditer(r"^iter (\d+): loss [\d.]+, time ([\d.]+)ms", open(sys.argv[2]).read(), re.M) if int(m[1]) >= 20]
print(f"{sys.argv[1]:12s} median {statistics.median(t):.1f} ms / iter, mean {statistics.mean(t):.1f} (iters 20-80, n={len(t)})" if t else f"{sys.argv[1]}: no timings")
EOF
  grep -m1 -E "Traceback|Error" /tmp/gpt2-timing-$name.out >> "$OUT"
done
echo "Job completed."
