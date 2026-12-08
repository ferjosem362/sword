#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# NEXTIUM — Setup nodos GPU (.13 y .14)
# Instala: NVIDIA drivers + CUDA + GPU Operator (desde master)
#
# Uso en el nodo GPU: bash setup_gpu_node.sh
# Uso en el master:   bash setup_gpu_node.sh --operator
# ══════════════════════════════════════════════════════════════════════════════

set -e

if [ "$1" == "--operator" ]; then
  # ── Instalar GPU Operator desde el master ──────────────────────────────────
  echo "Installing NVIDIA GPU Operator via Helm..."
  helm repo add nvidia https://helm.ngc.nvidia.com/nvidia 2>/dev/null || true
  helm repo update

  kubectl create namespace gpu-operator 2>/dev/null || true

  helm install gpu-operator nvidia/gpu-operator \
    -n gpu-operator \
    --set driver.enabled=true \
    --set toolkit.enabled=true \
    --wait

  echo "✅ GPU Operator installed"
  echo ""
  echo "Waiting for GPU detection (may take 5-10 min)..."
  sleep 30
  kubectl get pods -n gpu-operator
  echo ""
  echo "Verify GPU availability:"
  kubectl get nodes -o json | grep -A2 "nvidia.com/gpu" | head -20
  exit 0
fi

# ── Setup en el nodo GPU directamente ─────────────────────────────────────────
echo "════════════════════════════════════════"
echo "  NEXTIUM — GPU Node setup"
echo "  $(hostname)"
echo "════════════════════════════════════════"

# 1. Verificar GPU
echo "[1/4] Checking GPU..."
if ! command -v nvidia-smi &> /dev/null; then
  echo "  Installing NVIDIA drivers..."
  sudo apt-get update -qq
  sudo apt-get install -y -qq nvidia-driver-535
  echo "  ⚠️  Reboot required after driver install"
  echo "  Run: sudo reboot"
  echo "  Then re-run this script"
  exit 0
fi

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "  ✅ GPU detected"

# 2. CUDA toolkit
echo "[2/4] Checking CUDA..."
if ! command -v nvcc &> /dev/null; then
  sudo apt-get install -y -qq nvidia-cuda-toolkit
fi
nvcc --version | grep release
echo "  ✅ CUDA ready"

# 3. NVMe storage check
echo "[3/4] Storage check..."
lsblk | grep -E "nvme|disk"
df -h / | tail -1
echo "  ✅ Storage OK"

# 4. Label para K8s (informativo)
echo "[4/4] K8s GPU labels (run on master):"
NODE=$(hostname)
echo "  kubectl label node $NODE node-role.kubernetes.io/gpu=gpu"
echo "  kubectl label node $NODE accelerator=nvidia-rtx4090"

echo ""
echo "════════════════════════════════════════"
echo "  ✅ GPU Node ready"
echo "  Next: bash scripts/setup_ollama.sh"
echo "════════════════════════════════════════"
