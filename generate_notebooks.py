import json
import os

def create_notebook(filename, cells):
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.9.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(notebook, f, indent=2, ensure_ascii=False)

def markdown_cell(source):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.split('\n')]
    }

def code_cell(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.split('\n')]
    }

# --- 01_ETL.ipynb ---
etl_cells = [
    markdown_cell("# Etapa 1: Identificación del Problema\nEn este cuaderno aplicaremos la primera fase de CRISP-ML.\nEl objetivo es predecir la supervivencia de los pasajeros del Titanic basándonos en características como la edad, sexo y clase en la que viajaban."),
    markdown_cell("# Etapa 2: Recolección de Datos\nCargaremos el archivo `titanic.csv` desde nuestro directorio local."),
    code_cell("import pandas as pd\nimport numpy as np\n\ndf = pd.read_csv('../data/titanic.csv')\ndf.head()"),
    markdown_cell("# Etapa 3: Preparación de Datos (ETL)\nVamos a realizar una limpieza de los datos, manejar valores nulos y transformar variables."),
    code_cell("# Revisamos valores nulos\ndf.isnull().sum()"),
    code_cell("# Rellenar valores nulos de Edad con la mediana\ndf['Age'] = df['Age'].fillna(df['Age'].median())\n\n# Rellenar valores nulos de 'Embarked' con la moda\ndf['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])\n\n# Eliminar la columna 'Cabin' ya que tiene demasiados nulos, y otras irrelevantes para nuestro modelo sencillo\ndf = df.drop(columns=['Cabin', 'Ticket', 'Name', 'PassengerId'])"),
    code_cell("# Transformar variables categóricas a numéricas\ndf['Sex'] = df['Sex'].map({'male': 0, 'female': 1})\ndf = pd.get_dummies(df, columns=['Embarked'], drop_first=True)"),
    code_cell("# Verificamos cómo quedó el dataset\ndf.head()"),
    code_cell("# Guardar el dataset limpio\ndf.to_csv('../data/titanic_cleaned.csv', index=False)\nprint('Datos limpios guardados en titanic_cleaned.csv')")
]

# --- 02_EDA.ipynb ---
eda_cells = [
    markdown_cell("# Análisis Exploratorio de Datos (EDA)\nEn esta fase analizaremos la distribución de los datos y cómo las características afectan la supervivencia."),
    code_cell("import pandas as pd\nimport matplotlib.pyplot as plt\nimport seaborn as sns\n\ndf = pd.read_csv('../data/titanic_cleaned.csv')\ndf.head()"),
    markdown_cell("## Supervivencia General"),
    code_cell("sns.countplot(x='Survived', data=df)\nplt.title('Distribución de Supervivencia (0 = No, 1 = Sí)')\nplt.show()"),
    markdown_cell("## Supervivencia por Sexo\nEs sabido que las mujeres tuvieron mayor prioridad en los botes salvavidas."),
    code_cell("sns.countplot(x='Survived', hue='Sex', data=df)\nplt.title('Supervivencia por Sexo (0=Hombre, 1=Mujer)')\nplt.show()"),
    markdown_cell("## Supervivencia por Clase (Pclass)"),
    code_cell("sns.countplot(x='Survived', hue='Pclass', data=df)\nplt.title('Supervivencia según Clase de Pasajero')\nplt.show()"),
    markdown_cell("## Matriz de Correlación"),
    code_cell("plt.figure(figsize=(10,8))\nsns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt='.2f')\nplt.title('Correlación entre variables')\nplt.show()")
]

# --- 03_Modeling.ipynb ---
modeling_cells = [
    markdown_cell("# Etapa 4 y 5: Ingeniería de Modelos y Evaluación\nVamos a entrenar un modelo de **Regresión Logística** para predecir la supervivencia y lo evaluaremos."),
    code_cell("import pandas as pd\nfrom sklearn.model_selection import train_test_split\nfrom sklearn.linear_model import LogisticRegression\nfrom sklearn.metrics import accuracy_score, classification_report, confusion_matrix\nimport pickle\n\ndf = pd.read_csv('../data/titanic_cleaned.csv')"),
    markdown_cell("## Separar variables predictoras (X) y objetivo (y)"),
    code_cell("X = df.drop('Survived', axis=1)\ny = df['Survived']\n\n# Dividir en datos de entrenamiento y prueba (80/20)\nX_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)"),
    markdown_cell("## Entrenar el Modelo"),
    code_cell("model = LogisticRegression(max_iter=1000)\nmodel.fit(X_train, y_train)"),
    markdown_cell("## Evaluar el Modelo"),
    code_cell("y_pred = model.predict(X_test)\nprint(f'Accuracy: {accuracy_score(y_test, y_pred):.2f}')\nprint('\\nReporte de Clasificación:')\nprint(classification_report(y_test, y_pred))\n\nprint('Matriz de Confusión:')\nprint(confusion_matrix(y_test, y_pred))"),
    markdown_cell("## Exportar el Modelo\nGuardamos el modelo entrenado en un archivo `.pkl` para su uso posterior en la fase de **Despliegue** con Streamlit."),
    code_cell("with open('../models/logistic_model.pkl', 'wb') as f:\n    pickle.dump(model, f)\nprint('Modelo guardado como logistic_model.pkl')")
]

if not os.path.exists('notebooks'):
    os.makedirs('notebooks')

create_notebook('notebooks/01_ETL.ipynb', etl_cells)
create_notebook('notebooks/02_EDA.ipynb', eda_cells)
create_notebook('notebooks/03_Modeling.ipynb', modeling_cells)
print("Notebooks creados con éxito.")
