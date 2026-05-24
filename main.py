"""
API de Clasificación de Género de Películas
Proyecto 2 - MIAD ML y NLP

Uso:
    uvicorn main:app --host 0.0.0.0 --port 8000

Endpoint principal:
    POST /predict
    Body: {"title": "...", "plot": "...", "year": 2005}
"""

import os
import re
import json
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import Optional

import nltk
nltk.download('wordnet',   quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('omw-1.4',   quiet=True)
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

import torch
from transformers import AutoTokenizer, AutoModel

# ──────────────────────────────────────────────
# Configuración de la aplicación
# ──────────────────────────────────────────────
app = FastAPI(
    title="Movie Genre Classifier API",
    description="Clasifica géneros de películas a partir del título, plot y año.",
    version="1.0.0"
)

# ──────────────────────────────────────────────
# Carga de artefactos (al iniciar el servidor)
# ──────────────────────────────────────────────
ARTIFACTS_DIR = os.getenv("ARTIFACTS_DIR", "artifacts")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Cargando artefactos desde: {ARTIFACTS_DIR}")
print(f"Dispositivo: {DEVICE}")

# TF-IDF vectorizadores
tfidf_A = joblib.load(f"{ARTIFACTS_DIR}/tfidf_A.pkl")
tfidf_B = joblib.load(f"{ARTIFACTS_DIR}/tfidf_B.pkl")
tfidf_C = joblib.load(f"{ARTIFACTS_DIR}/tfidf_C.pkl")

# Clasificadores LR
clf_A  = joblib.load(f"{ARTIFACTS_DIR}/clf_A.pkl")
clf_B  = joblib.load(f"{ARTIFACTS_DIR}/clf_B.pkl")
clf_C  = joblib.load(f"{ARTIFACTS_DIR}/clf_C.pkl")
clf_D  = joblib.load(f"{ARTIFACTS_DIR}/clf_D.pkl")
clf_R  = joblib.load(f"{ARTIFACTS_DIR}/clf_R.pkl")
clf_Db = joblib.load(f"{ARTIFACTS_DIR}/clf_Db.pkl")

# MultiLabelBinarizer (géneros)
le           = joblib.load(f"{ARTIFACTS_DIR}/label_binarizer.pkl")
best_weights = np.load(f"{ARTIFACTS_DIR}/best_weights.npy")
GENRES       = list(le.classes_)

# Pesos individuales del ensemble (misma estructura de v6)
W_A  = float(best_weights[0])
W_B  = float(best_weights[1])
W_C  = float(best_weights[2])
W_D  = float(best_weights[3])  # Concat RoBERTa+DistilBERT
W_R  = float(best_weights[4])  # RoBERTa solo
W_Db = float(best_weights[5])  # DistilBERT solo

print(f"Géneros cargados ({len(GENRES)}): {GENRES}")

# Modelos Transformer (DistilBERT para la API — más ligero)
# RoBERTa-large es ~1.3 GB, en producción usamos DistilBERT para ambos embeddings
print("Cargando DistilBERT para inferencia...")
BERT_MODEL      = "distilbert-base-uncased"
bert_tokenizer  = AutoTokenizer.from_pretrained(BERT_MODEL)
bert_model      = AutoModel.from_pretrained(BERT_MODEL).to(DEVICE)
bert_model.eval()
print("Modelos cargados correctamente.")

# ──────────────────────────────────────────────
# Preprocesamiento (idéntico al notebook v6)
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
    """Genera todas las representaciones de texto necesarias."""
    era    = get_era(year)
    decade = f"decade_{(year // 10) * 10}"

    text_full = (
        clean_lemma(title) + " " +
        clean_lemma(plot)  + " " +
        era + " " + decade
    )
    text_raw = (
        clean_raw(title) + " " +
        clean_raw(plot)  + " " +
        era + " " + decade
    )
    text_bert = f"{title.strip()} [{year}]: {plot.strip()}"

    return text_full, text_raw, text_bert


def get_bert_embedding(text: str, max_len: int = 512) -> np.ndarray:
    """Genera embedding DistilBERT con mean pooling."""
    enc = bert_tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=max_len,
        return_tensors="pt"
    )
    enc = {k: v.to(DEVICE) for k, v in enc.items()}
    with torch.no_grad():
        out  = bert_model(**enc)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        emb  = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
    return emb.cpu().numpy()

# ──────────────────────────────────────────────
# Esquemas de entrada y salida
# ──────────────────────────────────────────────
class PredictionRequest(BaseModel):
    title: str = Field(..., example="The Dark Knight")
    plot:  str = Field(..., example="When the menace known as the Joker wreaks havoc and chaos on the people of Gotham, Batman must accept one of the greatest psychological and physical tests of his ability to fight injustice.")
    year:  int = Field(..., ge=1880, le=2030, example=2008)

class PredictionResponse(BaseModel):
    title:       str
    year:        int
    genres:      dict
    top_3_genres: list

# ──────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "message": "Movie Genre Classifier API — Proyecto 2 MIAD",
        "version": "1.0.0",
        "endpoints": {
            "POST /predict": "Clasificar géneros de una película",
            "GET  /genres":  "Listar géneros disponibles",
            "GET  /health":  "Estado del servidor"
        }
    }

@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE, "genres_loaded": len(GENRES)}

@app.get("/genres")
def list_genres():
    return {"genres": GENRES, "total": len(GENRES)}

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """
    Predice la probabilidad de cada género para una película dada.

    - **title**: título de la película
    - **plot**: sinopsis / plot de la película
    - **year**: año de lanzamiento
    """
    try:
        # 1. Preprocesamiento
        text_full, text_raw, text_bert = preprocess(
            request.title, request.plot, request.year
        )

        # 2. Embeddings BERT
        emb = get_bert_embedding(text_bert)

        # 3. Predicciones TF-IDF
        X_A = tfidf_A.transform([text_full])
        X_B = tfidf_B.transform([text_raw])
        X_C = tfidf_C.transform([text_raw])

        pred_A  = clf_A.predict_proba(X_A)
        pred_B  = clf_B.predict_proba(X_B)
        pred_C  = clf_C.predict_proba(X_C)
        pred_D  = clf_D.predict_proba(emb)  # Concat (se usa DistilBERT como proxy)
        pred_R  = clf_R.predict_proba(emb)  # RoBERTa proxy
        pred_Db = clf_Db.predict_proba(emb) # DistilBERT

        # 4. Ensemble ponderado
        probs = (
            W_A  * pred_A  +
            W_B  * pred_B  +
            W_C  * pred_C  +
            W_D  * pred_D  +
            W_R  * pred_R  +
            W_Db * pred_Db
        )[0]

        # 5. Formatear respuesta
        genre_probs = {
            genre: round(float(prob), 4)
            for genre, prob in zip(GENRES, probs)
        }
        top_3 = sorted(genre_probs.items(), key=lambda x: x[1], reverse=True)[:3]

        return {
            "title":        request.title,
            "year":         request.year,
            "genres":       genre_probs,
            "top_3_genres": [{"genre": g, "probability": p} for g, p in top_3]
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch")
def predict_batch(requests: list[PredictionRequest]):
    """Predice géneros para múltiples películas en una sola solicitud."""
    return [predict(r) for r in requests]
