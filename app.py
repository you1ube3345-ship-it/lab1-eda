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
        series_clean = X_ref[col].dropna()
        is_int_col = pd.api.types.is_integer_dtype(X_ref[col]) or col.lower() in {"age", "wiek"}

        if is_int_col:
            min_val = int(series_clean.min()) if not series_clean.empty else 0
            max_val = int(series_clean.max()) if not series_clean.empty else 100
            default_val = int(round(series_clean.median())) if not series_clean.empty else min_val
            default_val = max(min_val, min(max_val, default_val))

            user_inputs[col] = st.number_input(
                f"Cecha: {col}",
                min_value=min_val,
                max_value=max_val,
                value=default_val,
                step=1,
            )
        else:
            min_val = float(series_clean.min()) if not series_clean.empty else 0.0
            max_val = float(series_clean.max()) if not series_clean.empty else 100.0
            default_val = float(series_clean.median()) if not series_clean.empty else min_val
            default_val = max(min_val, min(max_val, default_val))

            user_inputs[col] = st.number_input(
                f"Cecha: {col}",
                min_value=min_val,
                max_value=max_val,
                value=default_val,
                step=1.0,
            )
    else:
        options = sorted(X_ref[col].dropna().astype(str).unique().tolist())
        user_inputs[col] = st.selectbox(f"Cecha: {col}", options=options)

if st.button("Wykonaj predykcję"):
    input_df = pd.DataFrame([user_inputs])
    prediction = pipeline.predict(input_df)[0]
    st.success(f"Wynik predykcji: {prediction}")