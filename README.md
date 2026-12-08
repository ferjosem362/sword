# NEXTIUM.AI — SWORD Platform

**Sovereign AI Research Platform for European Enterprise**

> *"I don't know the infrastructure. I built it."*

---

## What is SWORD?

SWORD (**S**overeign **W**orkflow for **O**pen **R**esearch **D**ata) is Nextium.ai's core platform — a Byzantine Fault Tolerant multi-model AI ensemble for pharmaceutical, biotech and regulatory research, operating entirely within EU jurisdiction.

### Key differentials

- **Sovereign by design** — data never leaves EU jurisdiction
- **BFT ensemble** — 5 models in parallel (4 cloud + 1 on-prem), ≥2/3 consensus required
- **Blockchain certified** — every inference certified on ISBE/RedISBe (Alastria)
- **NAS scoring** — Sensitivity/Specificity/PPV/NPV on every response
- **25+ data sources** — PubMed, Scopus, CORE, ChEMBL, ClinicalTrials, EPO, EUR-Lex, BOE...
- **8 user profiles** — Researcher, Hospital Pharmacist, HTA Evaluator, Medical Affairs, Clinician, Market Access, Biotech, Pharmacovigilance

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    NEXTIUM SWORD                             │
│                                                             │
│  Frontend (pubmed_ui.html)  ←→  FastAPI (pubmed_server.py) │
│           ↓                              ↓                  │
│  BFT Orchestrator (nextium_bft.py)    25+ APIs             │
│           ↓                                                 │
│  ┌─────────────────────────────────┐                       │
│  │  5 Models in parallel           │                       │
│  │  GPT-5.5 · Opus 4.6 · Gemini   │                       │
│  │  Grok 4.1 · Mistral on-prem    │                       │
│  └─────────────────────────────────┘                       │
│           ↓                                                 │
│  BFT Consensus → Judge Mistral → NAS Score → ISBE TX      │
└─────────────────────────────────────────────────────────────┘

K8s Cluster (Lab Phase 0.0):
  .9  master   · Firebat AM08 Pro · Ryzen 5 7430U · 32GB
  .10 worker-1 · Minisforum UM790 · Ryzen 9 7940HS · 32GB
  .11 worker-2 · Minisforum UM790 · Ryzen 9 7940HS · 32GB
  .12 worker-3 · Venoen M5 · i9-9880H · 48GB
  .13 gpu-1    · Custom · RTX 4090 Suprim Liquid X · 24GB VRAM
  .14 gpu-2    · Custom · RTX 4090 Suprim Liquid X · 24GB VRAM
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env with your API keys
```

### 3. Start PubMed RAG Connector

```bash
source .env
python3 core/pubmed_server.py
# → http://localhost:8000
```

### 4. Start BFT Orchestrator

```bash
python3 core/nextium_bft.py --server
# → http://localhost:8080/ensemble
# → http://localhost:8080/ensemble/batch
# → http://localhost:8080/health
```

### 5. Open frontend

```
http://localhost:8000
```

Select your profile (Researcher, HTA Evaluator, etc.) and start querying.

---

## Project Structure

```
sword/
├── core/
│   ├── pubmed_server.py      # FastAPI — 78 endpoints, 25+ data sources
│   ├── nextium_bft.py        # BFT Ensemble Orchestrator
│   └── nextium_auth.py       # Auth, users, projects, alerts
├── frontend/
│   └── pubmed_ui.html        # Full frontend — 25 tabs, 8 user profiles
├── config/
│   ├── nextium_apis.py       # API connectors + placeholders
│   ├── roles.py              # User role definitions
│   └── models/
│       └── Modelfile.nextium # Custom Mistral for pharma
├── k8s/                      # Kubernetes manifests
├── scripts/                  # Cluster setup scripts
├── docs/                     # Runbooks (K8s + Ollama)
└── tests/                    # Unit + integration tests
```

---

## Data Sources

| Source | Type | Auth | Status |
|--------|------|------|--------|
| PubMed / NCBI | Literature | API key | ✅ Active |
| Scopus (Elsevier) | Literature | API key | ✅ Active |
| Mendeley | References | OAuth2 | ✅ Active |
| CORE | Open Access | API key | ✅ Active |
| ClinicalTrials.gov | Trials | None | ✅ Active |
| OpenFDA | Regulatory | API key | ✅ Active |
| ChEMBL | Chemistry | None | ✅ Active |
| PubChem | Chemistry | None | ✅ Active |
| CIMA AEMPS | Spain drugs | None | ✅ Active |
| Europe PMC | Literature | None | ✅ Active |
| bioRxiv / medRxiv | Preprints | None | ✅ Active |
| arXiv | Preprints | None | ✅ Active |
| OpenAlex | Literature | None | ✅ Active |
| Semantic Scholar | Literature | None | ✅ Active |
| EUR-Lex | Legal EU | None | ✅ Active |
| BOE España | Legal ES | None | ✅ Active |
| EPO OPS | Patents | OAuth2 | ⏳ Pending |
| Lens.org | Patents | Bearer | ⏳ Pending |
| Web of Science | Literature | API key | ⏳ Pending |
| WIPO PatentScope | Patents | API key | ⏳ Pending |
| NICE | HTA UK | API key | ⏳ Pending |
| DrugBank | DDI | API key | ⏳ Pending |

---

## BFT Query Cost (30 simultaneous, flagship models)

| Component | Cost/query |
|-----------|-----------|
| GPT-5.5 | ~$0.0000154 |
| Claude Opus 4.6 | ~$0.0000133 |
| Gemini 2.5 Pro | ~$0.0000043 |
| Grok 4.1 | ~$0.0000003 |
| Mistral on-prem | ~$0.0000001 |
| **Total BFT** | **~$0.0000334** |
| **NXT price** | **$0.05 – $0.10** |
| **Margin** | **~97%** |

---

## Blockchain Certification

Every inference is certified on **ISBE/RedISBe** (Alastria Hyperledger Besu network):

```json
{
  "nxt_id": "a3f8b2c1d9e4",
  "consensus": "Pembrolizumab shows OS benefit...",
  "confidence": 0.94,
  "nas_score": { "sensitivity": 96.5, "specificity": 95.1, "ppv": 98.8, "npv": 93.4, "nas": 95.9 },
  "blockchain_tx": "0x7f3a...",
  "certified": true,
  "timestamp": "2026-05-09T10:30:00Z"
}
```

---

## Legal & Compliance

- Entity: **Cygnus Smart Investments SL** (Spain)
- Trademark: **Nextium.ai** — EUIPO application in progress (27 EU countries)
- Data sovereignty: **100% EU+EEA+UK** jurisdiction
- Blockchain audit trail: **AI Act compliant** (Alastria member)
- Standards in progress: **ISO 27001**

---

## Contact

**nextium@nextium.ai** | **nextium.ai**

*Nextium.ai — Sovereign AI Infrastructure for Europe · Madrid 2026*
