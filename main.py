"""
API de Clasificación de Género de Películas
Proyecto 2 - MIAD ML y NLP
Versión ligera: solo TF-IDF + Regresión Logística (funciona en Render Free)
"""

import os
import re
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import nltk
nltk.download('wordnet',   quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('omw-1.4',   quiet=True)
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

# ──────────────────────────────────────────────
# Inicializar app
# ──────────────────────────────────────────────
app = FastAPI(
    title="Movie Genre Classifier API",
    description="Predice la probabilidad de géneros de una película a partir de su título, plot y año.",
    version="1.0.0"
)

# ──────────────────────────────────────────────
# Cargar artefactos al iniciar
# ──────────────────────────────────────────────
ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", "artifacts")

print("Cargando modelos TF-IDF...")
tfidf_A = joblib.load(f"{ARTIFACTS_DIR}/tfidf_A.pkl")
tfidf_B = joblib.load(f"{ARTIFACTS_DIR}/tfidf_B.pkl")
tfidf_C = joblib.load(f"{ARTIFACTS_DIR}/tfidf_C.pkl")
clf_A   = joblib.load(f"{ARTIFACTS_DIR}/clf_A.pkl")
clf_B   = joblib.load(f"{ARTIFACTS_DIR}/clf_B.pkl")
clf_C   = joblib.load(f"{ARTIFACTS_DIR}/clf_C.pkl")
le      = joblib.load(f"{ARTIFACTS_DIR}/label_binarizer.pkl")
GENRES  = list(le.classes_)
print(f"Modelos cargados. Géneros disponibles: {len(GENRES)}")

# ──────────────────────────────────────────────
# Preprocesamiento (igual que el notebook v6)
# ──────────────────────────────────────────────
lemmatizer = WordNetLemmatizer()
stop_words  = set(stopwords.words("english"))

def clean_lemma(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return " ".join([
        lemmatizer.lemmatize(w)
        for w in text.split()
        if w not in stop_words and len(w) > 2
    ])

def clean_raw(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def get_era(year: int) -> str:
    if year < 1930: return "era_silent"
    if year < 1950: return "era_classic"
    if year < 1970: return "era_golden"
    if year < 1990: return "era_new"
    if year < 2005: return "era_modern"
    return "era_recent"

def preprocess(title: str, plot: str, year: int):
    era    = get_era(year)
    decade = f"decade_{(year // 10) * 10}"
    text_full = (clean_lemma(title) + " " + clean_lemma(plot) + " " + era + " " + decade)
    text_raw  = (clean_raw(title)   + " " + clean_raw(plot)   + " " + era + " " + decade)
    return text_full, text_raw

# ──────────────────────────────────────────────
# Esquemas de entrada
# ──────────────────────────────────────────────
class PredictionRequest(BaseModel):
    title: str = Field(..., example="The Dark Knight")
    plot:  str = Field(..., example="When the menace known as the Joker wreaks havoc on Gotham, Batman must fight injustice.")
    year:  int = Field(..., ge=1880, le=2030, example=2008)

# ──────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "mensaje"   : "API Clasificacion de Generos de Peliculas - Proyecto 2 MIAD",
        "version"   : "1.0.0",
        "endpoints" : {
            "POST /predict" : "Clasificar generos de una pelicula",
            "GET  /genres"  : "Listar generos disponibles",
            "GET  /health"  : "Estado del servidor"
        }
    }

@app.get("/health")
def health():
    return {
        "status"          : "ok",
        "modelos_cargados": ["TF-IDF A", "TF-IDF B", "TF-IDF C"],
        "generos"         : len(GENRES)
    }

@app.get("/genres")
def list_genres():
    return {"generos": GENRES, "total": len(GENRES)}

@app.post("/predict")
def predict(request: PredictionRequest):
    """
    Predice la probabilidad de cada genero para una pelicula.

    - **title**: titulo de la pelicula
    - **plot**: sinopsis de la pelicula
    - **year**: año de lanzamiento
    """
    try:
        text_full, text_raw = preprocess(request.title, request.plot, request.year)

        pred_A = clf_A.predict_proba(tfidf_A.transform([text_full]))[0]
        pred_B = clf_B.predict_proba(tfidf_B.transform([text_raw]))[0]
        pred_C = clf_C.predict_proba(tfidf_C.transform([text_raw]))[0]

        # Ensemble ponderado
        probs = 0.50 * pred_A + 0.25 * pred_B + 0.25 * pred_C

        genre_probs = {
            genre: round(float(prob), 4)
            for genre, prob in zip(GENRES, probs)
        }
        top_3 = sorted(genre_probs.items(), key=lambda x: x[1], reverse=True)[:3]

        return {
            "titulo"        : request.title,
            "anio"          : request.year,
            "probabilidades": genre_probs,
            "top_3_generos" : [{"genero": g, "probabilidad": p} for g, p in top_3]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ──────────────────────────────────────────────
# Punto de entrada para Render
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port)
