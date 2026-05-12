# Proyecto Machine Learning Titanic - CRISP-ML

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=for-the-badge&logo=python&logoColor=white)
![Jupyter Notebook](https://img.shields.io/badge/Jupyter-F37626.svg?style=for-the-badge&logo=Jupyter&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/scikit_learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
![HTML5](https://img.shields.io/badge/html5-%23E34F26.svg?style=for-the-badge&logo=html5&logoColor=white)

Este repositorio contiene un proyecto completo de Machine Learning (End-to-End) aplicando el ciclo de vida **CRISP-ML** sobre la base de datos de supervivencia del Titanic extraída de Kaggle.

## 📂 Estructura del Proyecto

*   `data/`: Contiene el dataset original `titanic.csv` y el dataset limpio `titanic_cleaned.csv` tras aplicar ETL.
*   `notebooks/`:
    *   `01_ETL.ipynb`: Identificación del problema, recolección y limpieza de datos (valores nulos, variables categóricas).
    *   `02_EDA.ipynb`: Análisis exploratorio profundo y visualización de datos usando matplotlib y seaborn.
    *   `03_Modeling.ipynb`: Ingeniería de características, entrenamiento y evaluación del modelo de **Regresión Logística**.
*   `models/`: Contiene el modelo exportado en formato binario `.pkl` listo para producción.
*   `app.py`: Aplicación web interactiva desarrollada con Streamlit para la fase de Despliegue.
*   `index.html`: Landing page estática que explica la metodología CRISP-ML, los objetivos y las variables (ideal para Github Pages).
*   `requirements.txt`: Lista de dependencias de Python necesarias.

## ⚙️ Fases CRISP-ML Cubiertas

1.  **Identificación del Problema:** Predecir supervivencia binaria.
2.  **Recolección de Datos:** Carga de datos de Kaggle.
3.  **Preparación de Datos:** Imputación de edades, puertos, y One-Hot Encoding.
4.  **Ingeniería de Modelos:** División Train/Test y aplicación de Regresión Logística.
5.  **Evaluación:** Medición de Accuracy y reporte de la Matriz de Confusión.
6.  **Despliegue & Mantenimiento:** Lanzamiento con UI/UX en Streamlit y HTML.

## 🚀 Cómo ejecutar localmente

1. Clona el repositorio o abre la carpeta en tu entorno local.
2. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```
3. Ejecuta los cuadernos Jupyter o el script generador para entrenar el modelo:
   ```bash
   python build_model.py
   ```
4. Ejecuta la aplicación web:
   ```bash
   streamlit run app.py
   ```
5. Abre `index.html` en tu navegador para ver la Landing Page del proyecto.

---
*Desarrollado para la demostración del ciclo completo de Machine Learning.*
