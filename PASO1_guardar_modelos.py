"""
PASO 1 — Agregar estas celdas AL FINAL del notebook v6 en Kaggle
para guardar todos los artefactos del modelo entrenado.
Ejecutar después de haber entrenado todos los modelos.
"""

# ============================================================
# CELDA 1: Instalar joblib (ya viene con sklearn, solo verificar)
# ============================================================
# !pip install joblib -q

# ============================================================
# CELDA 2: Guardar artefactos del modelo
# ============================================================
import joblib
import os

# Crear carpeta de artefactos
os.makedirs('/kaggle/working/artifacts', exist_ok=True)

# 1. Guardar vectorizadores TF-IDF (fit sobre train)
joblib.dump(tfidf_A, '/kaggle/working/artifacts/tfidf_A.pkl')
joblib.dump(tfidf_B, '/kaggle/working/artifacts/tfidf_B.pkl')
joblib.dump(tfidf_C, '/kaggle/working/artifacts/tfidf_C.pkl')
print('TF-IDF vectorizadores guardados.')

# 2. Guardar clasificadores LR entrenados con 100% de datos
# (los clf_A_f, clf_B_f, clf_C_f, clf_D_f, clf_R_f, clf_Db_f)
joblib.dump(clf_A_f,  '/kaggle/working/artifacts/clf_A.pkl')
joblib.dump(clf_B_f,  '/kaggle/working/artifacts/clf_B.pkl')
joblib.dump(clf_C_f,  '/kaggle/working/artifacts/clf_C.pkl')
joblib.dump(clf_D_f,  '/kaggle/working/artifacts/clf_D.pkl')
joblib.dump(clf_R_f,  '/kaggle/working/artifacts/clf_R.pkl')
joblib.dump(clf_Db_f, '/kaggle/working/artifacts/clf_Db.pkl')
print('Clasificadores LR guardados.')

# 3. Guardar MultiLabelBinarizer (clases de géneros)
joblib.dump(le, '/kaggle/working/artifacts/label_binarizer.pkl')
print('LabelBinarizer guardado.')

# 4. Guardar pesos óptimos del ensemble
import numpy as np
np.save('/kaggle/working/artifacts/best_weights.npy', best_weights)
print('Pesos del ensemble guardados.')

# 5. Guardar la función de preprocesamiento como referencia
config = {
    'N_LABELS': N_LABELS,
    'GENRES': list(le.classes_),
    'best_weights': best_weights.tolist(),
    'C_values': {
        'C_A': float(C_A), 'C_B': float(C_B), 'C_C': float(C_C),
        'C_D': float(C_D)
    }
}
import json
with open('/kaggle/working/artifacts/config.json', 'w') as f:
    json.dump(config, f, indent=2)
print('Config guardada.')

print('\nArtefactos guardados en /kaggle/working/artifacts/')
print('Descarga la carpeta artifacts/ desde Kaggle → Output → Download')
