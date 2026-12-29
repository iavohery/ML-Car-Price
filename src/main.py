"""
API FastAPI pour estimer le prix d'une voiture et expliquer les résultats
avec une fourchette de prix, les principaux facteurs et les performances du modèle.

Lancer avec :
    uvicorn main:app --reload
"""

import json
import pickle

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# On récupère le modèle entraîné ainsi que les colonnes utilisées lors de l'entraînement.
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("columns.pkl", "rb") as f:
    columns = pickle.load(f)

# Les métriques sont chargées si le fichier existe, sinon on garde une indication.
try:
    with open("model_metrics.json", "r") as f:
        model_metrics = json.load(f)
except FileNotFoundError:
    model_metrics = {"note": "Métriques non disponibles (modèle entraîné avant leur ajout)"}


app = FastAPI(title="API Prédiction Prix Voiture", version="2.0")


# Permet à l'application web de communiquer avec cette API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class CarFeatures(BaseModel):
    prod_year: int = Field(..., example=2019, description="Année de production")
    mileage: float = Field(..., example=80000)
    engine_volume: float = Field(..., example=2.0)
    cylinders: float = Field(..., example=4)
    airbags: int = Field(..., example=6)
    levy: float = Field(0, example=800)
    leather_interior: bool = Field(..., example=True)
    turbo: bool = Field(False, example=False)
    manufacturer: str = Field(..., example="TOYOTA")
    category: str = Field(..., example="Sedan")
    fuel_type: str = Field(..., example="Petrol")
    gear_box_type: str = Field(..., example="Automatic")
    drive_wheels: str = Field(..., example="Front")
    wheel: str = Field(..., example="Left wheel")
    color: str = Field(..., example="Black")


def set_category(row: pd.DataFrame, prefix: str, value: str):
    # Active la colonne correspondant à la catégorie choisie, si elle existe.
    col_name = f"{prefix}_{value}"
    if col_name in row.columns:
        row[col_name] = 1


def build_feature_row(car: CarFeatures) -> pd.DataFrame:
    # Prépare une ligne avec les mêmes colonnes que celles utilisées pour entraîner le modèle.
    row = pd.DataFrame(0, index=[0], columns=columns)

    row["Car Age"] = 2026 - car.prod_year
    row["Mileage"] = car.mileage
    row["Engine volume"] = car.engine_volume
    row["Cylinders"] = car.cylinders
    row["Airbags"] = car.airbags
    row["Levy"] = car.levy
    row["Leather interior"] = int(car.leather_interior)

    if "Turbo" in row.columns:
        row["Turbo"] = int(car.turbo)

    # Ajoute les catégories de la voiture dans le format attendu par le modèle.
    set_category(row, "Manufacturer", car.manufacturer.upper())
    set_category(row, "Category", car.category)
    set_category(row, "Fuel type", car.fuel_type)
    set_category(row, "Gear box type", car.gear_box_type)
    set_category(row, "Drive wheels", car.drive_wheels)
    set_category(row, "Wheel", car.wheel)
    set_category(row, "Color", car.color)

    return row


def humanize_feature_name(name: str) -> str:
    """Rend les noms des caractéristiques plus faciles à lire."""
    for prefix in ["Manufacturer_", "Category_", "Fuel type_", "Gear box type_",
                   "Drive wheels_", "Wheel_", "Color_", "Doors_"]:
        if name.startswith(prefix):
            return f"{prefix.rstrip('_')}: {name[len(prefix):]}"
    return name


@app.get("/")
def health_check():
    return {"status": "ok", "message": "API prédiction prix voiture opérationnelle"}


@app.get("/model-info")
def get_model_info():
    """Retourne les métriques pour consulter les performances du modèle."""
    return model_metrics


@app.get("/categories")
def get_categories():
    """
    Retourne les catégories que le modèle connaît réellement.
    Elles sont récupérées directement depuis les colonnes sauvegardées
    après l'entraînement.
    """
    prefixes = {
        "manufacturer": "Manufacturer_",
        "category": "Category_",
        "fuel_type": "Fuel type_",
        "gear_box_type": "Gear box type_",
        "drive_wheels": "Drive wheels_",
        "wheel": "Wheel_",
        "color": "Color_",
    }
    result = {}
    for field, prefix in prefixes.items():
        values = sorted(
            col[len(prefix):] for col in columns if col.startswith(prefix)
        )
        result[field] = values
    return result


@app.post("/predict")
def predict_price(car: CarFeatures):
    """Retourne le prix estimé à partir des informations de la voiture."""
    row = build_feature_row(car)
    prediction = model.predict(row)[0]
    return {"predicted_price": round(float(prediction), 2)}


@app.post("/predict-explain")
def predict_with_explanation(car: CarFeatures):
    """
    Retourne une prédiction accompagnée de quelques explications :
    la fourchette de prix et les caractéristiques qui influencent le plus le résultat.
    """
    row = build_feature_row(car)

    if hasattr(model, "estimators_"):
        # On compare les prédictions des arbres pour mesurer leur dispersion.
        tree_predictions = np.array([tree.predict(row)[0] for tree in model.estimators_])
        mean_pred = float(tree_predictions.mean())
        std_pred = float(tree_predictions.std())
        low = round(mean_pred - 1.96 * std_pred, 2)
        high = round(mean_pred + 1.96 * std_pred, 2)
        n_trees = len(tree_predictions)
    else:
        # Si le modèle n'est pas une forêt d'arbres, on utilise directement sa prédiction.
        mean_pred = float(model.predict(row)[0])
        low = high = round(mean_pred, 2)
        n_trees = None

    # Récupère les cinq caractéristiques les plus importantes, si le modèle les fournit.
    top_factors = []
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        top_idx = importances.argsort()[::-1][:5]
        top_factors = [
            {
                "feature": humanize_feature_name(columns[i]),
                "importance": round(float(importances[i]), 4),
            }
            for i in top_idx
        ]

    return {
        "predicted_price": round(mean_pred, 2),
        "price_range": {"low": low, "high": high},
        "confidence_level": "95%",
        "n_trees_used": n_trees,
        "top_factors": top_factors,
        "model_metrics": model_metrics,
    }