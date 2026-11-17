# Usage: source scripts/env.sh
export SALT_ROOT=/home/bcsu/cs595final/salt
# Use VQ-BeT's bundled RVQ implementation alongside its checkpoint, without
# overwriting the separately installed vector-quantize-pytorch distribution.
export PYTHONPATH="$SALT_ROOT/external/vq_bet_official${PYTHONPATH:+:$PYTHONPATH}"
eval "$(conda shell.bash hook)"
conda activate salt
export PRISMATIC_DATA_ROOT="${PRISMATIC_DATA_ROOT:-/scratch/si630w26_class_root/si630w26_class/bcsu/salt/datasets}"
export MS2_REAL2SIM_ASSET_DIR=$SALT_ROOT/external/SimplerEnv/ManiSkill2_real2sim/data
export MS_ASSET_DIR=$MS2_REAL2SIM_ASSET_DIR
export HF_HOME=/home/bcsu/.cache/huggingface
export TOKENIZERS_PARALLELISM=false
