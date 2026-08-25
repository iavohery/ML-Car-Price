"""
API FastAPI pour prédire le prix d'une voiture à partir de son modèle
entraîné (model.pkl, columns.pkl).

Lancer avec :
    uvicorn main:app --reload

Puis ouvrir : http://127.0.0.1:8000/docs  (interface de test automatique)
"""

import pickle
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

# ============================================================
# 1. Charger le modèle et les colonnes une seule fois au démarrage
# ============================================================
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("columns.pkl", "rb") as f:
    columns = pickle.load(f)

app = FastAPI(title="API Prédiction Prix Voiture", version="1.0")


# ============================================================
# 2. Définir le format des données attendues en entrée
# ============================================================
# Pydantic valide automatiquement les types (erreur claire si l'utilisateur
# envoie du texte à la place d'un nombre, par exemple)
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
    """Active la bonne colonne one-hot si elle existe."""
    col_name = f"{prefix}_{value}"
    if col_name in row.columns:
        row[col_name] = 1
    # sinon : catégorie de référence (drop_first=True), rien à faire


# ============================================================
# 3. Construire la ligne de features au format attendu par le modèle
# ============================================================
def build_feature_row(car: CarFeatures) -> pd.DataFrame:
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

    set_category(row, "Manufacturer", car.manufacturer.upper())
    set_category(row, "Category", car.category)
    set_category(row, "Fuel type", car.fuel_type)
    set_category(row, "Gear box type", car.gear_box_type)
    set_category(row, "Drive wheels", car.drive_wheels)
    set_category(row, "Wheel", car.wheel)
    set_category(row, "Color", car.color)

    return row


@app.get("/")
def health_check():
    """Endpoint simple pour vérifier que l'API tourne."""
    return {"status": "ok", "message": "API prédiction prix voiture opérationnelle"}


@app.post("/predict")
def predict_price(car: CarFeatures):
    """Reçoit les caractéristiques d'une voiture, retourne le prix prédit."""
    row = build_feature_row(car)
    prediction = model.predict(row)[0]
    return {"predicted_price": round(float(prediction), 2)}
