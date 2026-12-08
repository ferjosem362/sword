"""
NEXTIUM SWORD — PubMed connector tests
Run: python3 -m pytest tests/test_pubmed.py -v
"""
import pytest, requests

BASE = "http://localhost:8000"

def test_health():
    r = requests.get(f"{BASE}/health", timeout=5)
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"

def test_search_basic():
    r = requests.get(f"{BASE}/api/search",
        params={"drug": "pembrolizumab", "condition": "NSCLC",
                "max_results": 5, "sort": "relevance",
                "cite_fmt": "vancouver"}, timeout=30)
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True
    assert data["count"] > 0
    assert len(data["articles"]) > 0

def test_search_scoring():
    r = requests.get(f"{BASE}/api/search",
        params={"drug": "pembrolizumab", "max_results": 3}, timeout=30)
    data = r.json()
    for art in data["articles"]:
        assert "scores" in art
        assert 0 <= art["scores"]["total"] <= 100

def test_trials():
    r = requests.get(f"{BASE}/api/trials",
        params={"drug": "pembrolizumab", "max_results": 5}, timeout=30)
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True

def test_interactions():
    r = requests.get(f"{BASE}/api/interactions",
        params={"drug": "warfarin"}, timeout=30)
    assert r.status_code == 200
    data = r.json()
    assert data["ok"] is True

def test_cima():
    r = requests.get(f"{BASE}/api/cima/search",
        params={"drug": "pembrolizumab"}, timeout=15)
    assert r.status_code == 200

def test_roles():
    r = requests.get(f"{BASE}/api/roles", timeout=5)
    assert r.status_code == 200
    data = r.json()
    assert "researcher" in data["roles"]
    assert "hta_evaluator" in data["roles"]

def test_api_status():
    r = requests.get(f"{BASE}/api/apis/status", timeout=5)
    assert r.status_code == 200
    data = r.json()
    assert "free_apis" in data
