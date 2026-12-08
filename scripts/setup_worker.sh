#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# NEXTIUM — Unir worker al cluster K8s
# Ejecutar en: .10 .11 .12 .15 .16
#
# Prerequisito: setup_all_nodes.sh completado
# Uso: bash setup_worker.sh <token> <hash> [node-name]
#
# Ejemplo:
#   bash setup_worker.sh \
#     abcdef.1234567890abcdef \
#     sha256:abc123... \
#     nextium-worker-1
# ══════════════════════════════════════════════════════════════════════════════

set -e
MASTER_IP="192.168.1.9"
TOKEN=$1
HASH=$2
NODE_NAME=${3:-"nextium-worker-$(hostname)"}

if [ -z "$TOKEN" ] || [ -z "$HASH" ]; then
  echo "Usage: bash setup_worker.sh <token> <hash> [node-name]"
  echo ""
  echo "Get token from master:"
  echo "  kubeadm token create --print-join-command"
  exit 1
fi

echo "════════════════════════════════════════"
echo "  NEXTIUM — Worker join"
echo "  Master: $MASTER_IP"
echo "  Node:   $NODE_NAME"
echo "════════════════════════════════════════"

sudo kubeadm join $MASTER_IP:6443 \
  --token $TOKEN \
  --discovery-token-ca-cert-hash $HASH

echo ""
echo "  ✅ Worker joined the cluster"
echo "  Run on master to add labels:"
echo "  kubectl label node $NODE_NAME node-role.kubernetes.io/worker=worker"
