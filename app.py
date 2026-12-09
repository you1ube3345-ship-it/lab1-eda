import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Laboratorium 4 — Aplikacja predykcyjna")
st.title("Laboratorium 4 — Wdrożenie modelu (Streamlit)")
st.write("Wybierz lub wpisz wartości cech, a następnie kliknij przycisk, aby wykonać predykcję.")

df = pd.read_csv("data/maksym_math_cleaned.csv")
drop_cols = [c for c in ["final_grade", "grade_1", "grade_2", "student_id", "passed_exam"] if c in df.columns]
X_ref = df.drop(columns=drop_cols)

pipeline = joblib.load("model_pipeline.joblib")

user_inputs = {}
for col in X_ref.columns:
    if pd.api.types.is_numeric_dtype(X_ref[col]):
        median_val = float(X_ref[col].median())
        user_inputs[col] = st.number_input(f"Cecha: {col}", value=median_val)
    else:
        options = sorted(X_ref[col].dropna().astype(str).unique().tolist())
        user_inputs[col] = st.selectbox(f"Cecha: {col}", options=options)

if st.button("Wykonaj predykcję"):
    input_df = pd.DataFrame([user_inputs])
    prediction = pipeline.predict(input_df)[0]
    st.success(f"Wynik predykcji: {prediction}")