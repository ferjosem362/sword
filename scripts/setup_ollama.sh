#!/bin/bash
# ══════════════════════════════════════════════════════════════════════════════
# NEXTIUM — Instalación y configuración de Ollama
# Ejecutar en nodos GPU: 192.168.1.13 y 192.168.1.14
#
# Uso: bash setup_ollama.sh [--judge]
#   --judge  → configura como nodo juez BFT (.14)
#              instala llama3:13b en lugar de llama3:8b
# ══════════════════════════════════════════════════════════════════════════════

set -e
IS_JUDGE=$([[ "$1" == "--judge" ]] && echo "true" || echo "false")

echo "════════════════════════════════════════"
echo "  NEXTIUM — Ollama setup"
echo "  Host: $(hostname) ($(hostname -I | awk '{print $1}'))"
echo "  Role: $([[ $IS_JUDGE == 'true' ]] && echo 'BFT Judge (.14)' || echo 'Primary RAG (.13)')"
echo "════════════════════════════════════════"

# ── 1. Instalar Ollama ────────────────────────────────────────────────────────
echo "[1/5] Installing Ollama..."
if command -v ollama &> /dev/null; then
  echo "  Ollama already installed: $(ollama --version)"
else
  curl -fsSL https://ollama.com/install.sh | sh
  echo "  ✅ Ollama installed"
fi

# ── 2. Configurar servicio ────────────────────────────────────────────────────
echo "[2/5] Configuring systemd service..."
sudo mkdir -p /etc/systemd/system/ollama.service.d
cat <<EOF | sudo tee /etc/systemd/system/ollama.service.d/override.conf
[Service]
Environment="OLLAMA_HOST=0.0.0.0:11434"
Environment="OLLAMA_NUM_PARALLEL=4"
Environment="OLLAMA_MAX_LOADED_MODELS=2"
Environment="OLLAMA_KEEP_ALIVE=10m"
Environment="OLLAMA_MODELS=/usr/share/ollama/.ollama/models"
EOF

sudo systemctl daemon-reload
sudo systemctl enable ollama
sudo systemctl restart ollama
sleep 3

# Verificar que arrancó
if sudo systemctl is-active --quiet ollama; then
  echo "  ✅ Ollama service running"
else
  echo "  ❌ Ollama failed to start"
  journalctl -u ollama -n 20
  exit 1
fi

# ── 3. Descargar modelos base (ambos nodos) ────────────────────────────────────
echo "[3/5] Pulling base models (this may take 20-40 min)..."

echo "  → mistral:latest (~4.1GB)..."
ollama pull mistral:latest

echo "  → mistral:7b-instruct (~4.1GB)..."
ollama pull mistral:7b-instruct

# ── 4. Modelos según rol ──────────────────────────────────────────────────────
echo "[4/5] Pulling role-specific models..."

if [[ $IS_JUDGE == "true" ]]; then
  echo "  → llama3:13b for HTA analysis (~8GB)..."
  ollama pull llama3:13b
else
  echo "  → llama3:8b for BFT ensemble (~4.7GB)..."
  ollama pull llama3:8b
  echo "  → nomic-embed-text for Qdrant RAG (~274MB)..."
  ollama pull nomic-embed-text
  echo "  → phi3:mini for quick tests (~2.3GB)..."
  ollama pull phi3:mini
fi

# ── 5. Crear Modelfile nextium-mistral ────────────────────────────────────────
echo "[5/5] Creating nextium-mistral custom model..."
cat > /tmp/Modelfile.nextium <<'MODELEOF'
FROM mistral:latest

SYSTEM """
You are a sovereign AI research assistant for Nextium.ai.
You specialize in pharmaceutical, biotech, clinical and regulatory research.
Answer ONLY based on the provided context.
Cite ALL claims with [PMID:XXX] or [Source:X] notation.
If evidence is insufficient, state: Insufficient evidence in provided literature.
Never hallucinate data, statistics or citations.
Be precise, scientific, and concise.
"""

PARAMETER temperature 0.1
PARAMETER top_p 0.9
PARAMETER num_ctx 8192
PARAMETER repeat_penalty 1.1
PARAMETER num_predict 800
MODELEOF

ollama create nextium-mistral -f /tmp/Modelfile.nextium
echo "  ✅ nextium-mistral created"

# ── Verificación final ────────────────────────────────────────────────────────
echo ""
echo "════════════════════════════════════════"
echo "  ✅ Ollama setup COMPLETE"
echo ""
echo "  Installed models:"
ollama list
echo ""
echo "  API endpoint:"
echo "  http://$(hostname -I | awk '{print $1}'):11434"
echo ""
echo "  Quick test:"
echo "  curl http://localhost:11434/api/tags"
echo "════════════════════════════════════════"
