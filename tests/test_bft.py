"""
NEXTIUM SWORD — BFT Orchestrator tests
Run: python3 -m pytest tests/test_bft.py -v
"""
import pytest, requests, asyncio, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'core'))

BFT_BASE = "http://localhost:8080"

SAMPLE_CONTEXT = """
[1] PMID:36265233 (2022) KEYNOTE-024 5-year update.
Pembrolizumab vs platinum-based chemotherapy in NSCLC with PD-L1 TPS ≥50%.
5-year OS rate: 31.9% vs 16.3%. Median OS: 26.3 vs 13.4 months. HR 0.62.
"""

def test_health():
    r = requests.get(f"{BFT_BASE}/health", timeout=5)
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "models" in data

def test_ensemble_single():
    r = requests.post(f"{BFT_BASE}/ensemble",
        json={
            "query": "What is the 5-year OS rate for pembrolizumab in KEYNOTE-024?",
            "context": SAMPLE_CONTEXT,
            "use_judge": False,
        }, timeout=120)
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True
    assert "consensus" in data
    assert "blockchain_tx" in data
    assert data["certified"] is True
    assert "nas_score" in data
    assert data["nas_score"]["nas"] > 0

def test_ensemble_batch():
    queries = [
        {"query": "What is pembrolizumab?", "context": SAMPLE_CONTEXT},
        {"query": "What is the HR for OS in KEYNOTE-024?", "context": SAMPLE_CONTEXT},
    ]
    r = requests.post(f"{BFT_BASE}/ensemble/batch",
        json={"queries": queries}, timeout=300)
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True
    assert data["count"] == 2
    assert "summary" in data
    assert data["summary"]["nxt_consumed"] == 2

def test_bft_consensus_logic():
    """Test the BFT consensus function directly."""
    from nextium_bft import bft_consensus, ModelResponse
    responses = [
        ModelResponse("m1","M1","p1","Pembrolizumab is an anti-PD1 antibody used in cancer",0,0,100,0),
        ModelResponse("m2","M2","p2","Pembrolizumab is a PD-1 checkpoint inhibitor for oncology",0,0,110,0),
        ModelResponse("m3","M3","p3","Pembrolizumab blocks PD-1 receptor in cancer treatment",0,0,90,0),
        ModelResponse("m4","M4","p4","ERROR",0,0,0,0,error="timeout",success=False),
    ]
    consensus, confidence, agreed = bft_consensus(responses)
    assert len(consensus) > 0
    assert 0 <= confidence <= 1
    assert agreed >= 1

def test_nas_computation():
    from nextium_bft import compute_nas, ModelResponse, NASScore
    responses = [
        ModelResponse("m1","M1","p1","The OS benefit is 26.3 months HR 0.62",0,0,0,0),
        ModelResponse("m2","M2","p2","Overall survival was 26.3 months hazard ratio 0.62",0,0,0,0),
        ModelResponse("m3","M3","p3","OS 26.3 vs 13.4 months, HR=0.62 in KEYNOTE-024",0,0,0,0),
    ]
    consensus = "OS was 26.3 months HR 0.62 in KEYNOTE-024"
    nas = compute_nas(responses, consensus)
    assert isinstance(nas, NASScore)
    assert nas.sensitivity > 0
    assert nas.nas > 0
