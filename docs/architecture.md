# NEXTIUM SWORD — Architecture

## Cluster Topology (Lab Phase 0.0)

```
Internet / APIs Cloud
         │
         │  BFT queries (GPT-5.5, Opus 4.6, Gemini 2.5, Grok 4.1)
         │
┌────────▼────────────────────────────────────────────────┐
│                 MikroTik CRS305 — 10GbE                  │
│                 192.168.1.0/24 subnet                     │
│                                                           │
│  .9 MASTER          .10 WORKER-1     .11 WORKER-2        │
│  Firebat AM08       Minisforum       Minisforum           │
│  Ryzen 5 7430U      Ryzen 9 7940HS   Ryzen 9 7940HS      │
│  32GB DDR4          32GB DDR5        32GB DDR5            │
│  control-plane      worker           worker               │
│                                                           │
│  .12 WORKER-3       .13 GPU-1        .14 GPU-2            │
│  Venoen M5          Custom PC        Custom PC            │
│  i9-9880H           RTX 4090 24GB   RTX 4090 24GB        │
│  48GB DDR4          Suprim Liq X    Suprim Liq X         │
│  worker             gpu-node        gpu-node             │
│                     [Ollama RAG]    [Ollama Judge]       │
│                                                           │
│  .15 WORKER-4 ⏳    .16 WORKER-5 ⏳                      │
│  Origimagic A3      Origimagic A3                         │
│  Ryzen 7 8745HS     Ryzen 7 8745HS                        │
│  32GB DDR5          32GB DDR5                             │
│  worker             worker                                │
└───────────────────────────────────────────────────────────┘
```

## BFT Query Flow

```
User Query
    │
    ▼
PubMed RAG Connector (port 8000)
    │
    ├─→ Fetch context from PubMed / Scopus / CORE / ...
    │
    ▼
BFT Orchestrator (port 8080)
    │
    ├─→ GPT-5.5 (OpenAI)        ┐
    ├─→ Claude Opus 4.6 (Anth.) │ parallel
    ├─→ Gemini 2.5 Pro (Google) │ async
    ├─→ Grok 4.1 (xAI)          │ calls
    └─→ Mistral on-prem (.13)   ┘
              │
              ▼
    BFT Consensus (≥2/3 agreement)
              │
              ▼
    Judge Mistral on-prem (.14)
              │
              ▼
    NAS Score (Sensitivity/Specificity/PPV/NPV)
              │
              ▼
    ISBE/RedISBe Certification (Alastria blockchain)
              │
              ▼
    Response + TX Hash + NAS Score
```

## Data Sources

```
Literature:    PubMed · Scopus · CORE · OpenAlex · Semantic Scholar
               arXiv · bioRxiv · medRxiv · Europe PMC · Mendeley
Clinical:      ClinicalTrials.gov · OpenFDA · EMA
Chemistry:     ChEMBL · PubChem
Regulatory:    EUR-Lex · BOE España · CIMA AEMPS · NICE
Patents:       EPO OPS · Lens.org · WIPO · USPTO PatentsView
```

## Cost Model

```
BFT query (5 models, ~1000 tokens):  ~0.002€
NXT price:                            0.05 - 0.10€
Gross margin:                         ~97%

30 simultaneous queries:              ~0.06€ total cost
Tier 2 rate limits:                   GPT: 5000 RPM · Claude: 500 RPM
```

## Sovereignty Stack

```
Jurisdiction:  100% EU + EEA + UK
Inference:     Mistral on-prem (judge) — data never leaves cluster
Blockchain:    ISBE/RedISBe (Alastria, Spain) — AI Act compliant
Auth:          HMAC tokens, no cloud auth provider
Storage:       Local K8s PVCs — no cloud storage
```
