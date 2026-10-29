#!/usr/bin/env bash
# Separate original Isaac Gym environment; no driver or existing-env changes.
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$task_root"
task_mode="${1:-cuda}"
if [[ "$task_mode" != cpu && "$task_mode" != cuda ]]; then
  echo "Usage: bash scripts/setup_soccer_env.sh [cpu|cuda]" >&2
  exit 2
fi
task_conda="${CONDA_EXE:-$(command -v conda || true)}"
if [[ -z "$task_conda" ]]; then
  for task_candidate in "$HOME/anaconda3/bin/conda" "$HOME/miniconda3/bin/conda"; do
    if [[ -x "$task_candidate" ]]; then task_conda="$task_candidate"; break; fi
  done
fi
if [[ -z "$task_conda" ]]; then
  echo "A conda installation is required; no system packages were changed." >&2
  exit 2
fi
task_name="soccer_legacy"
if [[ "$task_mode" == cuda ]]; then task_name="soccer_legacy_cuda"; fi
task_prefix="${SOCCER_ENV_PREFIX:-$("$task_conda" info --base)/envs/$task_name}"
if [[ "$task_prefix" == *' '* ]]; then
  echo "Use a prefix without spaces: PyTorch 2.4's extension linker does not quote -L paths." >&2
  exit 2
fi
if [[ ! -x "$task_prefix/bin/python" ]]; then
  "$task_conda" create -p "$task_prefix" --override-channels -c conda-forge \
    python=3.8 pip=24.3.1 numpy=1.23.5 pinocchio=2.7.0 -y
else
  "$task_conda" install -p "$task_prefix" --override-channels -c conda-forge \
    python=3.8 pip=24.3.1 numpy=1.23.5 pinocchio=2.7.0 -y
fi
task_python="$task_prefix/bin/python"
export PATH="$task_prefix/bin:$PATH"
export LD_LIBRARY_PATH="$task_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CPATH="$task_prefix/include${CPATH:+:$CPATH}"
export PYTHONNOUSERSITE=1
export MAX_JOBS="${MAX_JOBS:-2}"
task_index=https://download.pytorch.org/whl/cpu
task_torch=2.4.1+cpu
task_vision=0.19.1+cpu
if [[ "$task_mode" == cuda ]]; then
  task_index=https://download.pytorch.org/whl/cu118
  task_torch=2.4.1+cu118
  task_vision=0.19.1+cu118
fi
"$task_python" -m pip install "torch==$task_torch" "torchvision==$task_vision" \
  --index-url "$task_index" --no-cache-dir \
  -c <(sed -E 's/\[[^]]*\]//' requirements-soccer-small.txt)
"$task_python" -m pip install -r requirements-soccer-small.txt
task_sdk="${ISAAC_GYM_ROOT:-$task_root/third_party/isaacgym}"
if [[ ! -f "$task_sdk/python/isaacgym/gymapi.py" ]]; then
  echo "Obtain Isaac Gym Preview 4 from NVIDIA and set ISAAC_GYM_ROOT to its extracted directory." >&2
  echo "https://developer.nvidia.com/isaac-gym" >&2
  exit 2
fi
"$task_python" -m pip install --no-deps --no-build-isolation -e "$task_sdk/python"
"$task_python" -m pip check
SOCCER_PYTHON="$task_python" ./soccer-small prepare
SOCCER_PYTHON="$task_python" ./soccer-small doctor --device "${task_mode/cuda/cuda:0}"
echo "Environment installed. Choose it with: SOCCER_PYTHON=$task_python"
echo "This checks imports/tensor bridge; run native-smoke and a T1 probe before training."
