# Sourced by the GPU jobs from /work/code: activates a Python environment that lives on the shared
# volume, building it only when it does not exist yet.
#
# On preemptible nodes every retry is a cold pod. Installing the training stack with pip took
# 5-8 minutes of each restart in the first run and could resolve to different versions between
# two segments of the same run. The environment is keyed on pyproject.toml and this file, so a
# dependency change builds a new one and a retry reuses the exact one its predecessor trained with.
ENV_KEY="$(cat pyproject.toml k8s/env.sh | sha256sum | cut -c1-12)"
VENV="/work/venvs/$ENV_KEY"
export PIP_CACHE_DIR=/work/pip-cache PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore
if [ ! -f "$VENV/.ready" ]; then
  echo "ENV: building $VENV"
  rm -rf "$VENV" && mkdir -p /work/venvs && python -m venv "$VENV"
  "$VENV/bin/pip" install -q --upgrade pip
  "$VENV/bin/pip" install -q -e ".[train,export]"
  "$VENV/bin/pip" install -q flash-linear-attention || echo "flash-linear-attention unavailable; Qwen3.5 gated-delta layers will use the slower reference kernel"
  "$VENV/bin/pip" freeze > "$VENV/freeze.txt"
  touch "$VENV/.ready"
  ENV_STATE=built
else
  echo "ENV: reusing $VENV"
  ENV_STATE=reused
fi
. "$VENV/bin/activate"
export ENV_STATE
python -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'cuda', torch.cuda.is_available())"
