#!/bin/bash
# 12x768 OpenWebText step time on one GPU, nothing else on it: LayerNorm vs. the best BW setting
# (ff 0.95, first 6 blocks, momentum 0.3, group 768), alternated (REPS, default "1 2"; appends to the log). Submit from the repo root:
#   sbatch -J timing13 nlp/study/timing13.sh
#SBATCH --account=network_research_swarch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --output=%x_%j.out
#SBATCH --time=1:00:00
source "${HOME}/.bashrc"; source activate env_python39
cd "${SLURM_SUBMIT_DIR}"; export PYTHONPATH="${PYTHONPATH:-}:${HOME}/batch_whitening"
OUT=nlp/study/logs/timing-o12.out
nvidia-smi --query-gpu=name --format=csv,noheader >> "$OUT"
BW="--normalization_type=full_bw --bw_renorm=True --bw_renorm_stats=batch --bw_group_size=768 --batch_center_mode=running_mean --bw_warmup=none --bw_fast=True --bw_side_stream=True --bw_whiten=ns_chol --bw_ns_iters=10 --bw_momentum=0.3 --bw_fix_factor=0.95 --bw_layers=6"
COMMON="--n_layer=12 --n_head=12 --n_embd=768 --dataset=openwebtext --data_root=/home/hsivan/.cache --learning_rate=6e-4 --max_iters=400 --eval_interval=100000 --eval_iters=2 --log_interval=1 --log_conditioning=False --wandb_log=False"
R="${REPS:-1 2}"
runs=(); for i in $R; do runs+=("ln-$i|--normalization_type=layer_norm" "bw-$i|$BW"); done
for run in "${runs[@]}"; do
  name=${run%%|*}; args=${run#*|}
  python -u nlp/nano_gpt/train.py $COMMON --out_dir=/tmp/out-o12-timing-$name $args > /tmp/o12-timing-$name.out 2>&1
  python - "$name" /tmp/o12-timing-$name.out >> "$OUT" <<'EOF'
import re, statistics, sys
t = [float(m[2]) for m in re.finditer(r"^iter (\d+): loss [\d.]+, time ([\d.]+)ms", open(sys.argv[2]).read(), re.M) if int(m[1]) >= 50]
print(f"{sys.argv[1]:6s} median {statistics.median(t):.1f} ms / iter, mean {statistics.mean(t):.1f} (iters 50-400, n={len(t)})" if t else f"{sys.argv[1]}: no timings")
EOF
done
echo "Job completed."
