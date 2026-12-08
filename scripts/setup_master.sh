#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# NEXTIUM — Inicialización del master K8s
# Ejecutar SOLO en: 192.168.1.9 (Firebat AM08 Pro)
#
# Prerequisito: setup_all_nodes.sh completado
# Uso: bash setup_master.sh
# ══════════════════════════════════════════════════════════════════════════════

set -e
MASTER_IP="192.168.1.9"
POD_CIDR="10.244.0.0/16"
NODE_NAME="nextium-master"

echo "════════════════════════════════════════"
echo "  NEXTIUM — Master initialization"
echo "  IP: $MASTER_IP"
echo "════════════════════════════════════════"

# ── 1. kubeadm init ───────────────────────────────────────────────────────────
echo "[1/4] Running kubeadm init..."
sudo kubeadm init \
  --apiserver-advertise-address=$MASTER_IP \
  --pod-network-cidr=$POD_CIDR \
  --node-name=$NODE_NAME

# ── 2. kubectl config ─────────────────────────────────────────────────────────
echo "[2/4] Configuring kubectl..."
mkdir -p $HOME/.kube
sudo cp -i /etc/kubernetes/admin.conf $HOME/.kube/config
sudo chown $(id -u):$(id -g) $HOME/.kube/config
echo "  ✅ kubectl configured"

# ── 3. Flannel CNI ────────────────────────────────────────────────────────────
echo "[3/4] Installing Flannel CNI..."
kubectl apply -f https://github.com/flannel-io/flannel/releases/latest/download/kube-flannel.yml
echo "  ✅ Flannel applied"

# ── 4. Metrics server ─────────────────────────────────────────────────────────
echo "[4/4] Installing Metrics Server..."
kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
kubectl patch deployment metrics-server -n kube-system \
  --type='json' -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'
echo "  ✅ Metrics server installed"

echo ""
echo "════════════════════════════════════════"
echo "  ✅ Master READY"
echo ""
echo "  Run on each worker:"
echo "  $(kubeadm token create --print-join-command 2>/dev/null)"
echo "════════════════════════════════════════"
