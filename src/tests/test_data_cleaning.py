"""
Tests unitaires pour data_cleaning.py

Lancer avec :
    pytest tests/test_data_cleaning.py -v
"""

import pandas as pd
import numpy as np
import pytest

from data_cleaning import (
    clean_mileage,
    clean_levy,
    clean_engine_volume,
    clean_doors,
    clean_leather_interior,
    compute_car_age,
    remove_price_outliers,
    remove_mileage_outliers,
    full_cleaning_pipeline,
)


def test_clean_mileage_removes_km_suffix():
    df = pd.DataFrame({"Mileage": ["186005 km", "50000 km"]})
    result = clean_mileage(df)
    assert result["Mileage"].tolist() == [186005.0, 50000.0]
    assert result["Mileage"].dtype == float


def test_clean_levy_replaces_dash_with_median():
    df = pd.DataFrame({"Levy": ["800", "-", "1000"]})
    result = clean_levy(df)
    # Le "-" doit être remplacé par la médiane de [800, 1000] = 900
    assert result["Levy"].tolist() == [800.0, 900.0, 1000.0]
    assert result["Levy"].isnull().sum() == 0


def test_clean_engine_volume_extracts_turbo():
    df = pd.DataFrame({"Engine volume": ["2.0 Turbo", "1.6"]})
    result = clean_engine_volume(df)
    assert result["Engine volume"].tolist() == [2.0, 1.6]
    assert result["Turbo"].tolist() == [1, 0]


def test_clean_doors_fixes_excel_bug():
    df = pd.DataFrame({"Doors": ["02-Mar", "04-May", ">5"]})
    result = clean_doors(df)
    assert result["Doors"].tolist() == ["2-3", "4-5", "5+"]


def test_clean_leather_interior_maps_yes_no():
    df = pd.DataFrame({"Leather interior": ["Yes", "No", "Yes"]})
    result = clean_leather_interior(df)
    assert result["Leather interior"].tolist() == [1, 0, 1]


def test_compute_car_age():
    df = pd.DataFrame({"Prod. year": [2019, 2021]})
    result = compute_car_age(df, current_year=2026)
    assert result["Car Age"].tolist() == [7, 5]
    assert "Prod. year" not in result.columns


def test_remove_price_outliers_drops_low_prices():
    df = pd.DataFrame({"Price": [50, 15000, 16000, 15500, 14800]})
    result = remove_price_outliers(df)
    assert 50 not in result["Price"].tolist()


def test_remove_mileage_outliers_drops_extreme_values():
    df = pd.DataFrame({"Mileage": [50000, 60000, 55000, 58000, 5000000]})
    result = remove_mileage_outliers(df)
    assert 5000000 not in result["Mileage"].tolist()


def test_full_cleaning_pipeline_no_missing_values_on_key_columns():
    """Test d'intégration : après le pipeline complet, plus de NaN
    sur les colonnes critiques."""
    df = pd.DataFrame({
        "ID": [1, 2, 3],
        "Price": [15000, 20000, 18000],
        "Levy": ["800", "-", "1200"],
        "Manufacturer": ["TOYOTA", "HONDA", "TOYOTA"],
        "Model": ["Corolla", "Civic", "Corolla"],
        "Prod. year": [2019, 2020, 2018],
        "Category": ["Sedan", "Sedan", "Jeep"],
        "Leather interior": ["Yes", "No", "Yes"],
        "Fuel type": ["Petrol", "Diesel", "Petrol"],
        "Engine volume": ["2.0", "1.6 Turbo", "2.5"],
        "Mileage": ["80000 km", "50000 km", "120000 km"],
        "Cylinders": [4, 4, 6],
        "Gear box type": ["Automatic", "Manual", "Automatic"],
        "Drive wheels": ["Front", "Front", "4x4"],
        "Doors": ["04-May", "04-May", "04-May"],
        "Wheel": ["Left wheel", "Left wheel", "Left wheel"],
        "Color": ["Black", "White", "Silver"],
        "Airbags": [6, 4, 8],
    })

    result = full_cleaning_pipeline(df, current_year=2026)

    assert result.isnull().sum().sum() == 0
    assert "Car Age" in result.columns
    assert "Prod. year" not in result.columns
    assert len(result) > 0
