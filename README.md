# 🚀 Análisis y Predicción de Éxito en Lanzamientos Espaciales

Este proyecto realiza un **análisis exploratorio de datos (EDA)** y un **modelo predictivo** sobre el dataset `Space_Corrected.csv`, que contiene información histórica de lanzamientos espaciales desde 1957 hasta la actualidad.

## 📂 Contenido del Proyecto

- **data/**
  - `Space_Corrected.csv` → Dataset original.
  - `processed/` → Datos procesados (`X_train`, `X_test`, `y_train`, `y_test`).
- **notebooks/**
  - `EDA_Space_Launches.ipynb` → Análisis exploratorio con visualizaciones.
- **src/**
  - `preprocess.py` → Limpieza y preparación de datos.
  - `train_model.py` → Entrenamiento y evaluación de modelos.
- **reports/**
  - `figures/` → Gráficos generados durante el análisis.
- **models/**
  - Modelos entrenados (`.joblib`).

---

## 🎯 Objetivos

1. Explorar y limpiar el dataset.
2. Analizar la evolución de los lanzamientos a lo largo de la historia.
3. Identificar los países y compañías más activos.
4. Calcular tasas de éxito por año y por agencia.
5. Entrenar un modelo de Machine Learning para predecir si un lanzamiento será exitoso.

---

## 📊 Análisis Exploratorio (EDA)

Incluye:
- Conteo de lanzamientos por año.
- Tasa de éxito por año.
- Ranking de compañías por número de lanzamientos.
- Tasa de éxito por compañía y país.
- Distribución de misiones por tipo y agencia.

Ejemplo de gráfico:

![Success Rate by Year](reports/figures/success_rate_by_year.png)

---

## 🤖 Modelado

- **Modelos probados:**
  - Regresión Logística
  - Random Forest
- **Métricas:**
  - ROC AUC
  - Accuracy
  - Matriz de confusión

Ejemplo de importancia de variables:

![Feature Importances](reports/figures/feature_importances.png)

---

## 🛠️ Tecnologías Utilizadas

- Python 3.x
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- Joblib

---


