#!/bin/bash
#SBATCH --job-name=org_ner
#SBATCH --partition=dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=128G
#SBATCH --time=119:00:00
#SBATCH --output=/home/satyartha.p/Manan/CVD_BERT_phase1/slurm_out_%j.txt
#SBATCH --error=/home/satyartha.p/Manan/CVD_BERT_phase1/slurm_err_%j.txt
#SBATCH --qos=common
#SBATCH --account=common

set -eo pipefail
echo "=============================="
echo "[info] date=$(date)"
echo "[info] host=$(hostname)"
echo "[info] jobid=${SLURM_JOB_ID}"
echo "=============================="

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export NUMEXPR_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export TOKENIZERS_PARALLELISM=true

source ~/miniconda3/etc/profile.d/conda.sh
conda activate CVD_NER_26

echo "[info] python: $(which python)"
python --version

# ── Change SCRIPT_PATH for each job ──────────────────────────────────────────
SCRIPT_PATH="/home/satyartha.p/Manan/CVD_BERT_phase1/org_ner.py"
echo "[info] Starting: $SCRIPT_PATH"
python "$SCRIPT_PATH" 

echo "[info] Job finished at $(date)"