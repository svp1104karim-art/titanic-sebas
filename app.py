import streamlit as st
import pandas as pd
import pickle
import os

# Configuracin de la pgina
st.set_page_config(
    page_title="Prediccin de Supervivencia - Titanic",
    page_icon="",
    layout="centered"
)

st.title(" Sobreviviras al Titanic?")
st.write("Esta aplicacin utiliza un modelo de Machine Learning (Regresin Logstica) para predecir si hubieras sobrevivido al desastre del Titanic basndose en tus caractersticas.")

# Cargar el modelo
@st.cache_resource
def load_model():
    model_path = os.path.join("models", "logistic_model.pkl")
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            return pickle.load(f)
    return None

model = load_model()

if model is None:
    st.error("No se encontr el modelo entrenado. Asegrate de ejecutar primero los cuadernos o el script build_model.py.")
else:
    # Formulario para ingresar datos
    st.subheader("Ingresa tus datos:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        pclass = st.selectbox("Clase del Pasajero (Pclass)", [1, 2, 3], format_func=lambda x: f"Clase {x}")
        sex = st.selectbox("Sexo", ["Hombre", "Mujer"])
        age = st.number_input("Edad", min_value=0.0, max_value=120.0, value=30.0, step=1.0)
    
    with col2:
        sibsp = st.number_input("Nmero de Hermanos/Cnyuges a bordo (SibSp)", min_value=0, max_value=10, value=0)
        parch = st.number_input("Nmero de Padres/Hijos a bordo (Parch)", min_value=0, max_value=10, value=0)
        fare = st.number_input("Tarifa del Ticket (Fare)", min_value=0.0, max_value=600.0, value=32.0, step=1.0)
        
    embarked = st.selectbox("Puerto de Embarque", ["Cherbourg (C)", "Queenstown (Q)", "Southampton (S)"])
    
    if st.button("Predecir Supervivencia", type="primary"):
        # Preprocesar datos para el modelo
        sex_num = 1 if sex == "Mujer" else 0
        
        # Mapeo de puertos para get_dummies (C no es necesario si drop_first=True elimina uno, pero la lgica exacta depende de get_dummies)
        # El modelo se entren con drop_first=True para Embarked. 
        # Valores de Embarked en los datos originales: C, Q, S. Si drop_first elimina C, quedan Q y S.
        embarked_Q = 1 if embarked == "Queenstown (Q)" else 0
        embarked_S = 1 if embarked == "Southampton (S)" else 0
        
        # Crear DataFrame con el input en el mismo orden que X_train
        # Columnas esperadas: Pclass, Sex, Age, SibSp, Parch, Fare, Embarked_Q, Embarked_S
        input_data = pd.DataFrame({
            "Pclass": [pclass],
            "Sex": [sex_num],
            "Age": [age],
            "SibSp": [sibsp],
            "Parch": [parch],
            "Fare": [fare],
            "Embarked_Q": [embarked_Q],
            "Embarked_S": [embarked_S]
        })
        
        # Realizar la prediccin
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0]
        
        st.divider()
        if prediction == 1:
            st.success(f"Felicidades! Hubieras **sobrevivido**. (Probabilidad: {probability[1]:.1%})")
            st.balloons()
        else:
            st.error(f"Oh no! **No** hubieras sobrevivido. (Probabilidad: {probability[0]:.1%})")
