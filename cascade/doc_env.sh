# Source this on any DoC node (Slurm job or lab box) before running cascade code.
#   source /vol/bitbucket/ag2124/cascade/doc_env.sh
export HUAWEI_DIR=/vol/bitbucket/ag2124          # common.py -> Data/, runs_cascade/, Pointcept/
export PATH=/vol/cuda/12.5.0/bin:$PATH
export LD_LIBRARY_PATH=/vol/cuda/12.5.0/lib64:${LD_LIBRARY_PATH:-}
export PYTHONPATH=/vol/bitbucket/ag2124/cascade:/vol/bitbucket/ag2124/Pointcept:${PYTHONPATH:-}
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TIMM_OFFLINE=1
source /vol/bitbucket/ag2124/pinna/bin/activate
cd /vol/bitbucket/ag2124/cascade
mkdir -p ../logs ../runs_cascade
