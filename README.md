# Laboratorium 1 — Środowisko i eksploracyjna analiza danych (EDA)

Repozytorium zawiera przygotowane środowisko pracy oraz notatnik `eda.ipynb` z eksploracyjną analizą danych na zbiorze `maksym_math_cleaned.csv` (opartym na `student_math_cleaned.csv`).

## Zakres wykonanych prac
- Konfiguracja środowiska wirtualnego oraz niezbędnych bibliotek (`pandas`, `scikit-learn`, `matplotlib`, `jupyter`).
- Wczytanie zbioru danych, sprawdzenie jego struktury, typów cech oraz analizę braków danych.
- Obliczenie statystyk opisowych, rozkładu kategorii/klas oraz macierzy korelacji.
- Uzupełnienie braków danych (`SimpleImputer`) wraz z uzasadnieniem wyboru zastosowanych metod.

## Struktura repozytorium
- `eda.ipynb` — notatnik z kodem, wynikami obliczeń, wykresami oraz komentarzami (EDA).
- `data/maksym_math_cleaned.csv` — plik danych wykorzystany w analizie.
- `.gitignore` — wykluczenie plików tymczasowych oraz środowiska wirtualnego.

# Laboratorium 2 — Modele klasyczne i pipeline
- `pipeline_models.ipynb` — budowa potoku przetwarzania danych (`ColumnTransformer`, `Pipeline`, `SimpleImputer`, `StandardScaler`, `OneHotEncoder`), utworzenie zmiennej docelowej oraz porównanie baseline, regresji logistycznej, k-NN i drzewa decyzyjnego w walidacji krzyżowej z analizą metryk i ich rozrzutu.

# Laboratorium 3 — Psy i koty (CNN i VGG16)
- `cnn_cats_dogs.ipynb` — przygotowanie zbiorów obrazów, budowa i trening własnej sieci CNN, analiza krzywych uczenia, transfer learning z `VGG16`, macierz pomyłek oraz zapis modelu i predykcja na nowym zdjęciu.

# Laboratorium 4 — Uczenie nienadzorowane i wdrożenie modelu
- `unsupervised_app.ipynb` — grupowanie danych algorytmem `k-means`, dobór liczby klastrów współczynnikiem sylwetki, redukcja wymiarowości `PCA` i wizualizacja 2D, zapis i wczytanie `Pipeline` (`joblib`), podsumowanie eksperymentów oraz plan prezentacji projektu.
- `app.py` — prosta aplikacja w `Streamlit` wykorzystująca zapisany pipeline do wykonywania predykcji.

# Laboratorium 5 — Prezentacje projektów i odtwarzalność
- Dodano plik `requirements.txt` z zależnościami potrzebnymi do uruchomienia projektu na innym komputerze.

### Jak uruchomić projekt lokalnie
```bash
pip install -r requirements.txt
streamlit run app.py