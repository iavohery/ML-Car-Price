"""
Fonctions de nettoyage des données, extraites de train.py pour être
réutilisables et testables indépendamment (sans relancer tout le pipeline
d'entraînement).

Utilisées par :
    - train.py (pipeline d'entraînement complet)
    - tests/test_data_cleaning.py (tests unitaires)
"""

import numpy as np
import pandas as pd


def clean_mileage(df: pd.DataFrame) -> pd.DataFrame:
    """Convertit '186005 km' -> 186005.0 (float)."""
    df = df.copy()
    df["Mileage"] = (
        df["Mileage"].astype(str).str.replace(" km", "", regex=False).astype(float)
    )
    return df


def clean_levy(df: pd.DataFrame) -> pd.DataFrame:
    """Remplace '-' par NaN, convertit en float, remplit par la médiane."""
    df = df.copy()
    df["Levy"] = df["Levy"].replace("-", np.nan).astype(float)
    df["Levy"] = df["Levy"].fillna(df["Levy"].median())
    return df


def clean_engine_volume(df: pd.DataFrame) -> pd.DataFrame:
    """Sépare '2.0 Turbo' en Engine volume=2.0 + colonne Turbo=1."""
    df = df.copy()
    df["Turbo"] = df["Engine volume"].astype(str).str.contains("Turbo").astype(int)
    df["Engine volume"] = (
        df["Engine volume"].astype(str).str.replace(" Turbo", "", regex=False).astype(float)
    )
    return df


def clean_doors(df: pd.DataFrame) -> pd.DataFrame:
    """Corrige le bug Excel classique ('04-May' -> '4-5')."""
    df = df.copy()
    doors_mapping = {
        "02-Mar": "2-3",
        "04-May": "4-5",
        ">5": "5+"
    }
    df["Doors"] = df["Doors"].replace(doors_mapping)
    return df


def clean_leather_interior(df: pd.DataFrame) -> pd.DataFrame:
    """Convertit 'Yes'/'No' en 1/0."""
    df = df.copy()
    df["Leather interior"] = df["Leather interior"].map({"Yes": 1, "No": 0})
    return df


def compute_car_age(df: pd.DataFrame, current_year: int = 2026) -> pd.DataFrame:
    """Ajoute 'Car Age' = current_year - Prod. year, supprime 'Prod. year'."""
    df = df.copy()
    df["Car Age"] = current_year - df["Prod. year"]
    df = df.drop(columns=["Prod. year"])
    return df


def remove_price_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime les prix aberrants (méthode IQR) et les prix <= 100."""
    df = df.copy()
    df = df[df["Price"] > 100]

    Q1 = df["Price"].quantile(0.25)
    Q3 = df["Price"].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df["Price"] >= Q1 - 1.5 * IQR) & (df["Price"] <= Q3 + 1.5 * IQR)]
    return df


def remove_mileage_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime les kilométrages aberrants (méthode IQR), qui faussent
    sinon fortement la corrélation Mileage/Price (quelques erreurs de
    saisie avec des valeurs délirantes suffisent à écraser le signal)."""
    df = df.copy()
    Q1 = df["Mileage"].quantile(0.25)
    Q3 = df["Mileage"].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df["Mileage"] >= max(0, Q1 - 1.5 * IQR)) & (df["Mileage"] <= Q3 + 1.5 * IQR)]
    return df


def full_cleaning_pipeline(df: pd.DataFrame, current_year: int = 2026) -> pd.DataFrame:
    """Applique tout le nettoyage dans l'ordre, comme dans train.py."""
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
