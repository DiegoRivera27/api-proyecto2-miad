"""
PASO 4 — Probar la API (local y en la nube)

Ejecutar con:
    python test_api.py                          # prueba local
    python test_api.py https://tu-url.render.com # prueba en nube
"""

import sys
import json
import urllib.request
import urllib.error

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000"

print(f"Probando API en: {BASE_URL}\n")

def post(endpoint, data):
    url     = f"{BASE_URL}{endpoint}"
    payload = json.dumps(data).encode("utf-8")
    req     = urllib.request.Request(
        url, data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())

def get(endpoint):
    url = f"{BASE_URL}{endpoint}"
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())

# ── Test 1: Health check ────────────────────────────────────────
print("=" * 60)
print("Test 1: Health check (GET /health)")
resp = get("/health")
print(json.dumps(resp, indent=2))

# ── Test 2: Película de acción ──────────────────────────────────
print("\n" + "=" * 60)
print("Test 2: The Dark Knight (Acción/Crimen/Drama)")
resp = post("/predict", {
    "title": "The Dark Knight",
    "plot": "When the menace known as the Joker wreaks havoc and chaos "
            "on the people of Gotham, Batman must accept one of the greatest "
            "psychological and physical tests of his ability to fight injustice.",
    "year": 2008
})
print(f"  Top 3 géneros predichos:")
for item in resp["top_3_genres"]:
    print(f"    {item['genre']:<15}: {item['probability']:.4f}")

# ── Test 3: Película de comedia romántica ───────────────────────
print("\n" + "=" * 60)
print("Test 3: When Harry Met Sally (Comedia/Romance)")
resp = post("/predict", {
    "title": "When Harry Met Sally",
    "plot": "Harry and Sally have known each other for years, and are very "
            "good friends, but they fear sex would ruin the friendship.",
    "year": 1989
})
print(f"  Top 3 géneros predichos:")
for item in resp["top_3_genres"]:
    print(f"    {item['genre']:<15}: {item['probability']:.4f}")

# ── Test 4: Película de terror ──────────────────────────────────
print("\n" + "=" * 60)
print("Test 4: The Shining (Terror/Drama)")
resp = post("/predict", {
    "title": "The Shining",
    "plot": "A family heads to an isolated hotel for the winter where a sinister "
            "presence influences the father into violence, while his psychic son "
            "sees horrific forebodings from both past and future.",
    "year": 1980
})
print(f"  Top 3 géneros predichos:")
for item in resp["top_3_genres"]:
    print(f"    {item['genre']:<15}: {item['probability']:.4f}")

# ── Test 5: Película de ciencia ficción ─────────────────────────
print("\n" + "=" * 60)
print("Test 5: Interstellar (Ciencia Ficción/Drama/Aventura)")
resp = post("/predict", {
    "title": "Interstellar",
    "plot": "A team of explorers travel through a wormhole in space in an "
            "attempt to ensure humanity's survival.",
    "year": 2014
})
print(f"  Top 3 géneros predichos:")
for item in resp["top_3_genres"]:
    print(f"    {item['genre']:<15}: {item['probability']:.4f}")

print("\n" + "=" * 60)
print("API funcionando correctamente.")
print(f"Documentación interactiva: {BASE_URL}/docs")
