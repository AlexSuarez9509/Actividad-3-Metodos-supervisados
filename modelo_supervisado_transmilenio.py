"""
Actividad 3 - Métodos supervisados (Árboles de decisión)
Proyecto: Sistema inteligente de transporte masivo - TransMilenio (San Mateo -> Calle 100)
Autor: Henry Alexander Urazan Suarez

Objetivo: predecir si un viaje llegará con RETRASO (> 15 min sobre el tiempo
programado) a partir de variables de contexto (hora, día, clima, ocupación, ruta).
Modelos: Árbol de decisión (clasificación) y Árbol de regresión (tiempo real).
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import (DecisionTreeClassifier, DecisionTreeRegressor,
                          export_text, plot_tree)
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay,
                             mean_absolute_error, r2_score)

# 1. CARGA DE DATOS ------------------------------------------------------------
df = pd.read_csv("C:/Users/38512120/Downloads/Repositorio completo en ZIP/datos/viajes_transmilenio.csv")
print("Registros:", df.shape[0], "| Columnas:", df.shape[1])
print(df.head(), "\n")

# 2. EXPLORACIÓN Y LIMPIEZA ----------------------------------------------------
print("Valores nulos por columna:\n", df.isnull().sum(), "\n")
print("Distribución de la clase 'retraso':\n", df["retraso"].value_counts(), "\n")
print(df.describe().round(2), "\n")

# 3. PREPARACIÓN DE VARIABLES --------------------------------------------------
# La ruta es categórica -> One-Hot Encoding
X = pd.get_dummies(df[["dia_semana", "fin_de_semana", "hora_salida", "hora_pico",
                       "transbordos", "tiempo_programado_min", "lluvia",
                       "evento_especial", "ocupacion_pct", "ruta"]],
                   columns=["ruta"], dtype=int)
y = df["retraso"]

# 4. DIVISIÓN ENTRENAMIENTO / PRUEBA (70 / 30) ----------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y)
print("Entrenamiento:", X_train.shape, "| Prueba:", X_test.shape, "\n")

# 5. MODELO 1: ÁRBOL DE DECISIÓN (CLASIFICACIÓN) ------------------------------
arbol = DecisionTreeClassifier(criterion="entropy", max_depth=4,
                               min_samples_leaf=20, random_state=42)
arbol.fit(X_train, y_train)
y_pred = arbol.predict(X_test)

print("=== RESULTADOS ÁRBOL DE DECISIÓN ===")
print("Exactitud (accuracy):", round(accuracy_score(y_test, y_pred), 3))
print(classification_report(y_test, y_pred))
print("Matriz de confusión:\n", confusion_matrix(y_test, y_pred, labels=["NO", "SI"]))
cv = cross_val_score(arbol, X, y, cv=5)
print("Validación cruzada (5 folds):", cv.round(3), "-> promedio", round(cv.mean(), 3), "\n")

# Reglas de decisión extraídas del árbol (capítulo 17: árboles -> reglas)
print("=== REGLAS DE DECISIÓN APRENDIDAS ===")
print(export_text(arbol, feature_names=list(X.columns)))

# Importancia de variables
imp = pd.Series(arbol.feature_importances_, index=X.columns).sort_values(ascending=False)
print("=== IMPORTANCIA DE VARIABLES ===\n", imp.round(3), "\n")

# 6. MODELO 2: ÁRBOL DE REGRESIÓN (TIEMPO REAL DE VIAJE) -----------------------
yr = df["tiempo_real_min"]
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X, yr, test_size=0.30, random_state=42)
reg = DecisionTreeRegressor(max_depth=5, min_samples_leaf=20, random_state=42)
reg.fit(Xr_tr, yr_tr)
pr = reg.predict(Xr_te)
print("=== RESULTADOS ÁRBOL DE REGRESIÓN ===")
print("MAE (error absoluto medio):", round(mean_absolute_error(yr_te, pr), 2), "min")
print("R2:", round(r2_score(yr_te, pr), 3), "\n")

# 7. PREDICCIÓN DE NUEVOS CASOS -----------------------------------------------
def predecir(dia, hora, lluvia, evento, ocupacion, ruta, transbordos, t_prog):
    caso = {c: 0 for c in X.columns}
    caso.update({"dia_semana": dia, "fin_de_semana": int(dia >= 5), "hora_salida": hora,
                 "hora_pico": int(hora in (6, 7, 8, 17, 18, 19) and dia < 5),
                 "transbordos": transbordos, "tiempo_programado_min": t_prog,
                 "lluvia": lluvia, "evento_especial": evento, "ocupacion_pct": ocupacion,
                 f"ruta_{ruta}": 1})
    fila = pd.DataFrame([caso])
    return arbol.predict(fila)[0], round(reg.predict(fila)[0], 1)

print("=== PREDICCIONES DE EJEMPLO ===")
casos = [("Lunes 7am, lluvia, bus lleno", (0, 7, 1, 0, 95, "G43-G45-B75", 2, 75)),
         ("Domingo 10am, seco, poca gente", (6, 10, 0, 0, 40, "G43-G45-B75", 2, 75)),
         ("Viernes 6pm, sin lluvia", (4, 18, 0, 0, 85, "G43-G12-B12", 2, 82))]
for nombre, args in casos:
    clase, minutos = predecir(*args)
    print(f"{nombre}: ¿Retraso? {clase} | Tiempo estimado: {minutos} min")

# 8. GRÁFICOS ------------------------------------------------------------------
plt.figure(figsize=(22, 10))
plot_tree(arbol, feature_names=X.columns, class_names=arbol.classes_,
          filled=True, rounded=True, fontsize=8)
plt.title("Árbol de decisión - Predicción de retraso TransMilenio")
plt.savefig("arbol_decision.png", dpi=120, bbox_inches="tight")

ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues")
plt.title("Matriz de confusión")
plt.savefig("matriz_confusion.png", dpi=120, bbox_inches="tight")

plt.figure(figsize=(8, 5))
imp[imp > 0].plot(kind="barh", color="#c8102e")
plt.gca().invert_yaxis(); plt.title("Importancia de variables")
plt.savefig("importancia_variables.png", dpi=120, bbox_inches="tight")
print("\nGráficos guardados: arbol_decision.png, matriz_confusion.png, importancia_variables.png")
