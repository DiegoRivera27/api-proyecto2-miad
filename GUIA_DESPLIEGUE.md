# Guía de Disponibilización — Proyecto 2 MIAD
## API de Clasificación de Género de Películas

---

## PASO 1 — Guardar los modelos en Kaggle

1. Abrir el notebook v6 en Kaggle
2. Al final del notebook, agregar una celda con el contenido de `PASO1_guardar_modelos.py`
3. Ejecutar la celda
4. Ir a **Output** (panel derecho) → descargar la carpeta `artifacts/`
5. Descomprimir en tu computador → deberías tener:
   ```
   artifacts/
   ├── tfidf_A.pkl
   ├── tfidf_B.pkl
   ├── tfidf_C.pkl
   ├── clf_A.pkl
   ├── clf_B.pkl
   ├── clf_C.pkl
   ├── clf_D.pkl
   ├── clf_R.pkl
   ├── clf_Db.pkl
   ├── label_binarizer.pkl
   ├── best_weights.npy
   └── config.json
   ```

---

## PASO 2 — Preparar el proyecto localmente

### Estructura de carpetas:
```
api_proyecto2/
├── main.py              ← código de la API
├── requirements.txt     ← dependencias
├── render.yaml          ← configuración Render
├── test_api.py          ← script de pruebas
└── artifacts/           ← modelos guardados (del Paso 1)
    ├── tfidf_A.pkl
    ├── ...
    └── config.json
```

### Probar localmente:
```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Iniciar el servidor
uvicorn main:app --host 0.0.0.0 --port 8000 --reload

# 3. En otra terminal, probar
python test_api.py

# 4. Ver documentación automática
# Abrir en el navegador: http://localhost:8000/docs
```

---

## PASO 3 — Subir a GitHub

```bash
# En la carpeta api_proyecto2/
git init
git add .
git commit -m "API clasificación géneros películas - Proyecto 2 MIAD"

# Crear repositorio en github.com y luego:
git remote add origin https://github.com/TU_USUARIO/api-proyecto2.git
git branch -M main
git push -u origin main
```

⚠️ **IMPORTANTE:** La carpeta `artifacts/` puede ser pesada (>500MB por los modelos).
Opciones:
- Opción A: Subir artifacts/ directamente a GitHub (si pesa < 100MB)
- Opción B: Usar Git LFS para archivos grandes
- Opción C: Usar Render con disco persistente y subir artifacts/ separado

Para opción A (más simple — funciona si artifacts/ < 100MB):
```bash
# No agregar .gitignore para artifacts/
git add artifacts/
git commit -m "Agregar artefactos del modelo"
git push
```

---

## PASO 4 — Desplegar en Render (gratis)

1. Ir a **https://render.com** → Sign Up (con GitHub)

2. Click en **"New +"** → **"Web Service"**

3. Conectar el repositorio de GitHub del Paso 3

4. Configurar:
   - **Name**: `movie-genre-classifier-miad`
   - **Region**: Oregon (US West)
   - **Branch**: `main`
   - **Runtime**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT`
   - **Plan**: `Free`

5. Click en **"Create Web Service"**

6. Esperar ~5-10 minutos mientras Render construye la imagen

7. La URL del servicio aparece en el dashboard:
   `https://movie-genre-classifier-miad.onrender.com`

---

## PASO 5 — Probar la API en producción

```bash
# Probar con la URL de Render
python test_api.py https://movie-genre-classifier-miad.onrender.com
```

O directamente en el navegador:
```
# Documentación interactiva (Swagger UI):
https://movie-genre-classifier-miad.onrender.com/docs

# Health check:
https://movie-genre-classifier-miad.onrender.com/health

# Ejemplo de predicción (POST):
curl -X POST "https://movie-genre-classifier-miad.onrender.com/predict" \
  -H "Content-Type: application/json" \
  -d '{"title":"The Dark Knight","plot":"When the Joker wreaks havoc on Gotham, Batman must fight injustice.","year":2008}'
```

---

## PASO 6 — Capturas para el informe

Tomar pantallazos de:
1. **Render dashboard** con el servicio corriendo (status: Live)
2. **URL del servicio** activa en el navegador
3. **Swagger UI** (`/docs`) mostrando los endpoints
4. **2 predicciones en /docs** usando el botón "Try it out":
   - Película 1: título + plot + año → géneros predichos
   - Película 2: otra película diferente → géneros predichos
5. **Script test_api.py** corriendo con la URL de producción

---

## Ejemplos de predicción para el informe

### Predicción 1 — Película de Acción/Crimen:
```json
POST /predict
{
  "title": "The Dark Knight",
  "plot": "When the menace known as the Joker wreaks havoc and chaos on the people of Gotham, Batman must accept one of the greatest psychological and physical tests of his ability to fight injustice.",
  "year": 2008
}
```

### Predicción 2 — Película de Comedia/Romance:
```json
POST /predict
{
  "title": "When Harry Met Sally",
  "plot": "Harry and Sally have known each other for years, and are very good friends, but they fear sex would ruin the friendship.",
  "year": 1989
}
```

---

## Solución de problemas comunes

| Error | Causa | Solución |
|-------|-------|----------|
| `ModuleNotFoundError` | Dependencia faltante | Agregar a requirements.txt |
| `FileNotFoundError: artifacts/` | Carpeta no subida | Verificar que artifacts/ está en git |
| `Memory exceeded` en Render | Modelos muy pesados | Usar plan Starter ($7/mes) o comprimir modelos |
| `Build timeout` | Instalación torch lenta | Usar versión CPU de torch en requirements.txt |
| Cold start lento (30s) | Plan Free de Render duerme | Normal en plan gratis |

### Si artifacts/ es muy pesado para GitHub:
Usar **Render Disk** (5GB gratis):
1. En Render → tu servicio → "Disks" → "Add Disk"
2. Mount Path: `/app/artifacts`
3. Subir archivos via SFTP o script de descarga automática

---

## Estructura del endpoint /predict para el informe

```
Entrada (Request Body):
  - title : string  → título de la película
  - plot  : string  → sinopsis/plot de la película  
  - year  : integer → año de lanzamiento (1880-2030)

Salida (Response):
  - title        : string → título ingresado
  - year         : integer → año ingresado
  - genres       : dict   → {género: probabilidad} para los 24 géneros
  - top_3_genres : list   → top 3 géneros con mayor probabilidad
```
