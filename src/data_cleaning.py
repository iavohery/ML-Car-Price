"""
Fonctions de nettoyage des données, extraites de train.py pour pouvoir
être réutilisées et testées indépendamment du pipeline d'entraînement.

Utilisées dans :
- train.py
- tests/test_data_cleaning.py
"""

import numpy as np
import pandas as pd


def clean_mileage(df: pd.DataFrame) -> pd.DataFrame:
    """Convertit le kilométrage en valeur numérique."""
    df = df.copy()
    df["Mileage"] = (
        df["Mileage"].astype(str).str.replace(" km", "", regex=False).astype(float)
    )
    return df


def clean_levy(df: pd.DataFrame) -> pd.DataFrame:
    """Remplace les valeurs manquantes par la médiane."""
    df = df.copy()
    df["Levy"] = df["Levy"].replace("-", np.nan).astype(float)
    df["Levy"] = df["Levy"].fillna(df["Levy"].median())
    return df


def clean_engine_volume(df: pd.DataFrame) -> pd.DataFrame:
    """Sépare la cylindrée de l'indication Turbo."""
    df = df.copy()
    df["Turbo"] = df["Engine volume"].astype(str).str.contains("Turbo").astype(int)
    df["Engine volume"] = (
        df["Engine volume"].astype(str).str.replace(" Turbo", "", regex=False).astype(float)
    )
    return df


def clean_doors(df: pd.DataFrame) -> pd.DataFrame:
    """Corrige les valeurs de portes modifiées par Excel."""
    df = df.copy()
    doors_mapping = {
        "02-Mar": "2-3",
        "04-May": "4-5",
        ">5": "5+"
    }
    df["Doors"] = df["Doors"].replace(doors_mapping)
    return df


def clean_leather_interior(df: pd.DataFrame) -> pd.DataFrame:
    """Convertit les réponses Yes/No en valeurs numériques."""
    df = df.copy()
    df["Leather interior"] = df["Leather interior"].map({"Yes": 1, "No": 0})
    return df


def compute_car_age(df: pd.DataFrame, current_year: int = 2026) -> pd.DataFrame:
    """Calcule l'âge du véhicule à partir de son année de production."""
    df = df.copy()
    df["Car Age"] = current_year - df["Prod. year"]
    df = df.drop(columns=["Prod. year"])
    return df


def remove_price_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Retire les prix trop éloignés des valeurs habituelles."""
    df = df.copy()
    df = df[df["Price"] > 100]

    Q1 = df["Price"].quantile(0.25)
    Q3 = df["Price"].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df["Price"] >= Q1 - 1.5 * IQR) & (df["Price"] <= Q3 + 1.5 * IQR)]
    return df


def remove_mileage_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Retire les kilométrages anormalement élevés ou faibles."""
    df = df.copy()
    Q1 = df["Mileage"].quantile(0.25)
    Q3 = df["Mileage"].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df["Mileage"] >= max(0, Q1 - 1.5 * IQR)) & (df["Mileage"] <= Q3 + 1.5 * IQR)]
    return df


def full_cleaning_pipeline(df: pd.DataFrame, current_year: int = 2026) -> pd.DataFrame:
    """Applique toutes les étapes de nettoyage dans le bon ordre."""
    df = df.drop_duplicates()
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    df = clean_mileage(df)
    df = clean_levy(df)
    df = clean_engine_volume(df)
    df = clean_doors(df)
    df = clean_leather_interior(df)

    df = df.dropna(subset=["Price"])

    for col in ["Prod. year", "Engine volume", "Mileage", "Cylinders", "Airbags"]:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].median())

    for col in ["Manufacturer", "Category", "Fuel type", "Gear box type",
                "Drive wheels", "Doors", "Wheel", "Color"]:
        if col in df.columns and df[col].isnull().sum() > 0:
            df[col] = df[col].fillna(df[col].mode()[0])

    df = df[df["Price"] > 100]
    df = df[(df["Prod. year"] >= 1990) & (df["Prod. year"] <= current_year)]
    df = df[df["Mileage"] >= 0]

    df = remove_price_outliers(df)
    df = remove_mileage_outliers(df)
    df = compute_car_age(df, current_year=current_year)

    return df