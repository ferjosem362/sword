#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# NEXTIUM — Setup base para TODOS los nodos K8s
# Ejecutar en: .9 .10 .11 .12 .13 .14 .15 .16
#
# Uso: bash setup_all_nodes.sh
# ══════════════════════════════════════════════════════════════════════════════

set -e
echo "════════════════════════════════════════"
echo "  NEXTIUM — Node base setup"
echo "  $(hostname) — $(date)"
echo "════════════════════════════════════════"

# ── 1. Deshabilitar swap ──────────────────────────────────────────────────────
echo "[1/6] Disabling swap..."
sudo swapoff -a
sudo sed -i '/ swap / s/^\(.*\)$/#\1/' /etc/fstab
echo "  ✅ Swap disabled"

# ── 2. Módulos kernel ─────────────────────────────────────────────────────────
echo "[2/6] Loading kernel modules..."
cat <<EOF | sudo tee /etc/modules-load.d/k8s.conf
overlay
br_netfilter
EOF
sudo modprobe overlay
sudo modprobe br_netfilter
echo "  ✅ Kernel modules loaded"

# ── 3. Parámetros de red ──────────────────────────────────────────────────────
echo "[3/6] Configuring sysctl..."
cat <<EOF | sudo tee /etc/sysctl.d/k8s.conf
net.bridge.bridge-nf-call-iptables  = 1
net.bridge.bridge-nf-call-ip6tables = 1
net.ipv4.ip_forward                 = 1
EOF
sudo sysctl --system > /dev/null 2>&1
echo "  ✅ Sysctl configured"

# ── 4. containerd ─────────────────────────────────────────────────────────────
echo "[4/6] Installing containerd..."
sudo apt-get update -qq
sudo apt-get install -y -qq containerd apt-transport-https ca-certificates curl gpg
sudo mkdir -p /etc/containerd
containerd config default | sudo tee /etc/containerd/config.toml > /dev/null
sudo sed -i 's/SystemdCgroup = false/SystemdCgroup = true/' /etc/containerd/config.toml
sudo systemctl restart containerd
sudo systemctl enable containerd
echo "  ✅ containerd installed"

# ── 5. kubeadm/kubelet/kubectl ────────────────────────────────────────────────
echo "[5/6] Installing K8s components v1.28..."
curl -fsSL https://pkgs.k8s.io/core:/stable:/v1.28/deb/Release.key \
  | sudo gpg --dearmor -o /etc/apt/keyrings/kubernetes-apt-keyring.gpg 2>/dev/null
echo 'deb [signed-by=/etc/apt/keyrings/kubernetes-apt-keyring.gpg] https://pkgs.k8s.io/core:/stable:/v1.28/deb/ /' \
  | sudo tee /etc/apt/sources.list.d/kubernetes.list > /dev/null
sudo apt-get update -qq
sudo apt-get install -y -qq kubelet kubeadm kubectl
sudo apt-mark hold kubelet kubeadm kubectl
sudo systemctl enable kubelet
echo "  ✅ K8s components installed"

# ── 6. Verificación ───────────────────────────────────────────────────────────
echo "[6/6] Verification..."
kubeadm version --output=short
kubectl version --client --output=yaml | grep gitVersion
echo "  ✅ All components ready"

echo ""
echo "════════════════════════════════════════"
echo "  ✅ Node base setup COMPLETE"
echo "  Next: run setup_master.sh on .9"
echo "  or    run setup_worker.sh on workers"
echo "════════════════════════════════════════"
