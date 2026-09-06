"""
Tests d'intégration pour l'API FastAPI (main.py).

IMPORTANT : ces tests chargent le VRAI model.pkl et columns.pkl.
Ils doivent donc être lancés depuis un dossier où ces fichiers existent
(générés au préalable par train.py).

Lancer avec :
    pytest tests/test_api.py -v
"""

import pytest
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


# Exemple de voiture valide, réutilisé dans plusieurs tests
VALID_CAR = {
    "prod_year": 2019,
    "mileage": 80000,
    "engine_volume": 2.0,
    "cylinders": 4,
    "airbags": 6,
    "levy": 800,
    "leather_interior": True,
    "turbo": False,
    "manufacturer": "TOYOTA",
    "category": "Sedan",
    "fuel_type": "Petrol",
    "gear_box_type": "Automatic",
    "drive_wheels": "Front",
    "wheel": "Left wheel",
    "color": "Black",
}


def test_health_check():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_with_valid_data_returns_price():
    response = client.post("/predict", json=VALID_CAR)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_price" in data
    assert isinstance(data["predicted_price"], float)


def test_predict_price_is_positive():
    response = client.post("/predict", json=VALID_CAR)
    data = response.json()
    assert data["predicted_price"] > 0


def test_predict_with_missing_required_field_returns_422():
    invalid_car = VALID_CAR.copy()
    del invalid_car["prod_year"]  # champ obligatoire manquant

    response = client.post("/predict", json=invalid_car)
    assert response.status_code == 422


def test_predict_with_wrong_type_returns_422():
    invalid_car = VALID_CAR.copy()
    invalid_car["mileage"] = "beaucoup"  # devrait être un nombre

    response = client.post("/predict", json=invalid_car)
    assert response.status_code == 422


def test_predict_higher_mileage_gives_different_price():
    """Vérifie que le modèle réagit bien aux changements d'input
    (et n'est pas une table statique)."""
    low_mileage_car = VALID_CAR.copy()
    low_mileage_car["mileage"] = 10000

    high_mileage_car = VALID_CAR.copy()
    high_mileage_car["mileage"] = 250000

    price_low = client.post("/predict", json=low_mileage_car).json()["predicted_price"]
    price_high = client.post("/predict", json=high_mileage_car).json()["predicted_price"]

    assert price_low != price_high


def test_predict_unknown_manufacturer_does_not_crash():
    """Une marque inconnue doit être traitée comme catégorie de référence,
    pas faire planter l'API."""
    car = VALID_CAR.copy()
    car["manufacturer"] = "MARQUE_INCONNUE_XYZ"

    response = client.post("/predict", json=car)
    assert response.status_code == 200


def test_predict_explain_returns_range_and_factors():
    response = client.post("/predict-explain", json=VALID_CAR)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_price" in data
    assert "price_range" in data
    assert data["price_range"]["low"] <= data["predicted_price"] <= data["price_range"]["high"]
    assert isinstance(data["top_factors"], list)
    assert len(data["top_factors"]) > 0


def test_model_info_returns_metrics():
    response = client.get("/model-info")
    assert response.status_code == 200


def test_categories_returns_expected_fields():
    response = client.get("/categories")
    assert response.status_code == 200
    data = response.json()
    expected_fields = {
        "manufacturer", "category", "fuel_type",
        "gear_box_type", "drive_wheels", "wheel", "color",
    }
    assert expected_fields.issubset(data.keys())
    # Chaque champ doit contenir au moins une valeur connue du modèle
    for field in expected_fields:
        assert isinstance(data[field], list)
        assert len(data[field]) > 0
