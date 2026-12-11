#!/usr/bin/env bash
# One-command cross-platform installer for ToxSB (Linux NVIDIA CUDA, AMD ROCm, macOS Apple Silicon MPS & CPU).
#
# Usage:
#   ./install.sh
#   ./install.sh --venv .venv --backend auto
#   ./install.sh --backend rocm
#   ./install.sh --backend cpu --no-fast

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/.venv"
BACKEND="auto"
CUDA_INDEX="cu128"
ROCM_INDEX="rocm6.3"
PYTHON_VERSION="3.12"
INSTALL_FAST="1"
EDITABLE="1"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --venv)
      VENV_DIR="$2"
      shift 2
      ;;
    --backend)
      BACKEND="$2"
      shift 2
      ;;
    --cuda-index)
      CUDA_INDEX="$2"
      shift 2
      ;;
    --rocm-index)
      ROCM_INDEX="$2"
      shift 2
      ;;
    --python)
      PYTHON_VERSION="$2"
      shift 2
      ;;
    --no-fast)
      INSTALL_FAST="0"
      shift
      ;;
    --wheel)
      EDITABLE="0"
      shift
      ;;
    -h|--help)
      echo "Usage: ./install.sh [--venv DIR] [--backend auto|cuda|rocm|mps|cpu] [--cuda-index cu128] [--rocm-index rocm6.3] [--python 3.12] [--no-fast] [--wheel]"
      exit 0
      ;;
    *)
      echo "[ToxSB] Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"

if [[ "${BACKEND}" == "auto" ]]; then
  if [[ "${OS_NAME}" == "Darwin" ]]; then
    if [[ "${ARCH_NAME}" == "arm64" ]]; then
      BACKEND="mps"
    else
      BACKEND="cpu"
    fi
  elif [[ "${OS_NAME}" == "Linux" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
      BACKEND="cuda"
    elif command -v rocminfo >/dev/null 2>&1 || command -v rocm-smi >/dev/null 2>&1 || [[ -d /opt/rocm ]]; then
      BACKEND="rocm"
    else
      BACKEND="cpu"
    fi
  else
    BACKEND="cpu"
  fi
fi

echo "[ToxSB] Platform: ${OS_NAME} (${ARCH_NAME}) | Selected backend: ${BACKEND}"

USE_UV="0"
if command -v uv >/dev/null 2>&1; then
  USE_UV="1"
fi

echo "[ToxSB] Creating virtual environment at: ${VENV_DIR}"
if [[ "${USE_UV}" == "1" ]]; then
  uv venv --python "${PYTHON_VERSION}" --seed "${VENV_DIR}"
else
  if ! command -v python3 >/dev/null 2>&1; then
    echo "[ToxSB] Error: neither 'uv' nor 'python3' found on PATH." >&2
    exit 1
  fi
  python3 -m venv "${VENV_DIR}"
fi

VENV_PY="${VENV_DIR}/bin/python"
TOXSB_BIN="${VENV_DIR}/bin/toxsb"

pip_install() {
  if [[ "${USE_UV}" == "1" ]]; then
    uv pip install --python "${VENV_PY}" "$@"
  else
    "${VENV_PY}" -m pip install "$@"
  fi
}

if [[ "${USE_UV}" == "0" ]]; then
  "${VENV_PY}" -m pip install --upgrade pip setuptools wheel
fi

echo "[ToxSB] Installing PyTorch (${BACKEND})..."
case "${BACKEND}" in
  cuda)
    pip_install --index-url "https://download.pytorch.org/whl/${CUDA_INDEX}" torch
    ;;
  rocm)
    pip_install --index-url "https://download.pytorch.org/whl/${ROCM_INDEX}" torch
    ;;
  mps)
    pip_install torch
    ;;
  cpu)
    if [[ "${OS_NAME}" == "Linux" ]]; then
      pip_install --index-url "https://download.pytorch.org/whl/cpu" torch
    else
      pip_install torch
    fi
    ;;
  *)
    echo "[ToxSB] Unsupported backend: ${BACKEND}" >&2
    exit 2
    ;;
esac

echo "[ToxSB] Installing ToxSB package..."
if [[ "${EDITABLE}" == "1" ]]; then
  pip_install -e "${SCRIPT_DIR}"
else
  pip_install "${SCRIPT_DIR}"
fi

if [[ "${OS_NAME}" == "Linux" && "${BACKEND}" == "cuda" && "${INSTALL_FAST}" == "1" ]]; then
  echo "[ToxSB] Installing optional Linux CUDA accelerator (flash-linear-attention)..."
  if ! pip_install flash-linear-attention; then
    echo "[ToxSB] Note: optional 'flash-linear-attention' install skipped; ToxSB still runs fast via built-in kernels."
  fi
fi

echo ""
echo "[ToxSB] Running hardware & kernel self-check..."
"${TOXSB_BIN}" check

echo ""
echo "=== ToxSB Install Complete! ==="
echo "  Activate venv:          source \"${VENV_DIR}/bin/activate\""
echo "  Start server:           \"${TOXSB_BIN}\" serve gen4"
echo "  List generations:       \"${TOXSB_BIN}\" models"
echo "  Generate OpenCode cfg:  \"${TOXSB_BIN}\" config opencode --write"
