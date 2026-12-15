#!/bin/bash
#SBATCH --job-name=setup-env
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
#
# One-time setup of a Python environment inside a Singularity overlay, on a CPU node.
# Run from the directory that holds the overlay file:
#
#   sbatch --account=<account> --partition=<cpu partition> \
#          --export=ALL,OVERLAY=overlay-15GB-500K.ext3,IMAGE=/share/apps/images/<image>.sif \
#          setup_env.sbatch
#
# Afterwards, `source /ext3/env.sh` inside the container activates the environment.

set -euo pipefail
: "${OVERLAY:?set OVERLAY to the overlay file}"
: "${IMAGE:?set IMAGE to a Singularity image}"
WORK=$(pwd)
INSTALLER=Miniforge3-Linux-x86_64.sh
[ -f "$INSTALLER" ] || curl -fsSL -o "$INSTALLER" \
  "https://github.com/conda-forge/miniforge/releases/latest/download/$INSTALLER"

singularity exec --bind /scratch --overlay "$OVERLAY:rw" "$IMAGE" /bin/bash -c "
set -euo pipefail
[ -x /ext3/miniforge3/bin/python ] || bash '$WORK/$INSTALLER' -b -p /ext3/miniforge3
cat > /ext3/env.sh <<'EOF'
source /ext3/miniforge3/etc/profile.d/conda.sh
conda activate base
export HF_HOME=/scratch/\$USER/hf_cache
EOF
source /ext3/env.sh
python -m pip install --quiet 'torch==2.10.*' 'transformers==5.4.0' accelerate numpy scipy \
  pandas pyarrow pyyaml huggingface_hub pytest
python -c 'import torch, transformers; print(\"torch\", torch.__version__, \"cuda\", torch.version.cuda, \"transformers\", transformers.__version__)'
"
