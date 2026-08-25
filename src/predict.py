"""
Script pour interroger le modèle entraîné : tu saisis les caractéristiques
d'une voiture, le script prédit son prix.

À exécuter dans le même dossier que model.pkl et columns.pkl
(générés par train.py).
"""

import pandas as pd
import pickle

# ============================================================
# 1. Charger le modèle et la liste des colonnes attendues
# ============================================================
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("columns.pkl", "rb") as f:
    columns = pickle.load(f)

print(f"Modèle chargé. Il attend {len(columns)} colonnes en entrée.\n")


def set_category(row, prefix, value):
    """
    Active (met à 1) la bonne colonne one-hot pour une variable catégorielle.
    Ex: set_category(row, "Manufacturer", "TOYOTA")
        -> cherche une colonne "Manufacturer_TOYOTA" et la met à 1
    Si la colonne n'existe pas, c'est probablement la catégorie de référence
    (celle supprimée par drop_first=True à l'entraînement) -> rien à faire,
    laisser tout à 0 pour cette variable revient au même.
    """
    col_name = f"{prefix}_{value}"
    if col_name in row.columns:
        row[col_name] = 1
    else:
        print(f"  (info : '{value}' traité comme catégorie de référence pour {prefix})")


# ============================================================
# 2. Construire une ligne vide avec exactement les mêmes colonnes
#    que celles utilisées à l'entraînement (tout à 0 par défaut)
# ============================================================
new_car = pd.DataFrame(0, index=[0], columns=columns)

# ============================================================
# 3. Saisie interactive des caractéristiques de la voiture
# ============================================================
print("=== Saisis les caractéristiques de la voiture ===\n")

prod_year = int(input("Année de production (ex: 2019) : "))
new_car["Car Age"] = 2026 - prod_year

new_car["Mileage"] = float(input("Kilométrage (ex: 80000) : "))
new_car["Engine volume"] = float(input("Cylindrée moteur (ex: 2.0) : "))
new_car["Cylinders"] = float(input("Nombre de cylindres (ex: 4) : "))
new_car["Airbags"] = int(input("Nombre d'airbags (ex: 6) : "))
new_car["Levy"] = float(input("Taxe/Levy (ex: 800, mets 0 si inconnu) : "))

leather = input("Intérieur cuir ? (oui/non) : ").strip().lower()
new_car["Leather interior"] = 1 if leather == "oui" else 0

turbo = input("Moteur turbo ? (oui/non) : ").strip().lower()
if "Turbo" in columns:
    new_car["Turbo"] = 1 if turbo == "oui" else 0

manufacturer = input("Marque (ex: TOYOTA) : ").strip().upper()
set_category(new_car, "Manufacturer", manufacturer)

category = input("Catégorie (ex: Sedan, Jeep, Hatchback) : ").strip()
set_category(new_car, "Category", category)

fuel = input("Carburant (ex: Petrol, Diesel, Hybrid) : ").strip()
set_category(new_car, "Fuel type", fuel)

gearbox = input("Boîte de vitesses (ex: Automatic, Manual, Tiptronic) : ").strip()
set_category(new_car, "Gear box type", gearbox)

drive = input("Roues motrices (ex: 4x4, Front, Rear) : ").strip()
set_category(new_car, "Drive wheels", drive)

wheel = input("Position du volant (ex: Left wheel, Right-hand drive) : ").strip()
set_category(new_car, "Wheel", wheel)

color = input("Couleur (ex: Black, White, Silver) : ").strip()
set_category(new_car, "Color", color)

# ============================================================
# 4. Prédiction
# ============================================================
prediction = model.predict(new_car)[0]

print(f"\n{'='*40}")
print(f"Prix prédit : {prediction:,.2f}")
print(f"{'='*40}")
