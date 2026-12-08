"""
Nextium.ai — Auth & User Management
Integrated into pubmed_server.py.
This file is kept here for reference and standalone use.
"""
# See pubmed_server.py — auth endpoints are included there.
# Roles, token generation and user storage are defined in pubmed_server.py.

ROLES = {
    "researcher":          {"label": "🔬 Researcher / Scientist",     "color": "2E75B6"},
    "hospital_pharmacist": {"label": "💊 Farmacéutico de Hospital",    "color": "00C8E8"},
    "hta_evaluator":       {"label": "🏥 Evaluador HTA",               "color": "2ECC71"},
    "medical_affairs":     {"label": "📊 Medical Affairs / MSL",       "color": "F39C12"},
    "clinician":           {"label": "⚕️ Clínico",                     "color": "E74C3C"},
    "market_access":       {"label": "💼 Market Access / Gerente",     "color": "9B59B6"},
    "biotech_researcher":  {"label": "🧬 Biotech Researcher",          "color": "1ABC9C"},
    "pharmacovigilance":   {"label": "🔐 Pharmacovigilance",           "color": "E67E22"},
}
