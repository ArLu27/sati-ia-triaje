"""
Entrena el modelo de triaje a partir de dataset_sintomas.csv (columnas: sintomas, nivel).

El CSV es ahora la ÚNICA fuente de datos: este script ya no lo sobrescribe.
Para agregar ejemplos, edita el CSV (idealmente con ayuda de personal de salud).
"""
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from nlp_engine import preprocesar_texto

CSV = "dataset_sintomas.csv"
SALIDA = "modelo_triaje.joblib"

df = pd.read_csv(CSV, encoding="utf-8")
df = df.dropna(subset=["sintomas", "nivel"]).drop_duplicates(subset="sintomas").reset_index(drop=True)
df["nivel"] = df["nivel"].astype(int)
df["sintomas_procesados"] = df["sintomas"].apply(preprocesar_texto)

conteo = df["nivel"].value_counts().sort_index()
print("Ejemplos por nivel:\n", conteo.to_string(), "\n")
if conteo.min() < 5:
    sys.exit("Cada nivel necesita al menos 5 ejemplos para validar con 5 particiones.")


def nuevo_modelo():
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, C=5.0, random_state=42)),
    ])


# Validación cruzada: todas las filas se evalúan como "no vistas" (más fiable que un test de 24 filas).
X, y = df["sintomas_procesados"], df["nivel"]
pred = cross_val_predict(nuevo_modelo(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42))

print("=" * 60)
print(f"Exactitud (validación cruzada 5 particiones): {accuracy_score(y, pred) * 100:.1f}%")
print("=" * 60)
print(classification_report(y, pred, zero_division=0))
print("Matriz de confusión (filas = nivel real, columnas = nivel predicho):")
print(pd.DataFrame(confusion_matrix(y, pred, labels=[1, 2, 3, 4, 5]),
                   index=[f"real {i}" for i in range(1, 6)], columns=[f"pred {i}" for i in range(1, 6)]))

# Métricas que importan en triaje: el error hacia "menos urgente" es el peligroso.
subtriaje = pred > y.values
grave = y.values <= 2
print("\n--- Seguridad ---")
print(f"Sub-triaje (predice MENOS urgente que lo real): {subtriaje.mean() * 100:.1f}% de los casos")
print(f"Sub-triaje en casos graves (real 1-2):          {subtriaje[grave].mean() * 100:.1f}%")
print(f"Casos graves clasificados como nivel 4-5:       {((pred >= 4) & grave).sum()} de {grave.sum()}")
print(f"Recall de graves (real 1-2 -> predicho 1-2):    {((pred <= 2) & grave).sum() / grave.sum() * 100:.1f}%")
print(f"Error medio en niveles (|real - predicho|):     {np.abs(pred - y.values).mean():.2f}")
print("\nOJO: estas cifras vienen de frases escritas por una sola persona y muy parecidas entre sí; "
      "sobreestiman el desempeño real. Valida con casos escritos por OTRAS personas y personal de salud.")

modelo = nuevo_modelo().fit(X, y)
joblib.dump(modelo, SALIDA)
print(f"\nModelo guardado en '{SALIDA}' (scikit-learn {sklearn.__version__}, {len(df)} ejemplos)")
print("Fija esa versión en requirements.txt:  scikit-learn==" + sklearn.__version__)