"""
Pipeline d'entraînement - Prédiction du prix des voitures
Dataset : Car Price Prediction Challenge (Kaggle)
Colonnes : ID, Price, Levy, Manufacturer, Model, Prod. year, Category,
           Leather interior, Fuel type, Engine volume, Mileage, Cylinders,
           Gear box type, Drive wheels, Doors, Wheel, Color, Airbags
"""

import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import mlflow
import mlflow.sklearn

# Nom de l'expérience : regroupe tous tes essais dans l'interface MLflow
mlflow.set_experiment("car_price_prediction")

# ============================================================
# ETAPE 1 : Chargement des données
# ============================================================
df = pd.read_csv("C:\\Iavohery Luckael\\Dev_pro\\Model_car_price\\data\\car_price_prediction.csv")  # <-- adapte le chemin si besoin

print("Aperçu du dataset :")
print(df.head())
print("\nInfos :")
print(df.info())
print("\nValeurs manquantes (détectées par pandas) :")
print(df.isnull().sum())

# ============================================================
# ETAPE 2 : Nettoyage des données
# ============================================================

# 2.1 - Supprimer les doublons
df = df.drop_duplicates()

# 2.2 - Supprimer la colonne "ID" : identifiant sans valeur prédictive
df = df.drop(columns=["ID"])

# 2.3 - Nettoyer "Mileage" : contient du texte, ex "186005 km"
df["Mileage"] = (
    df["Mileage"].astype(str).str.replace(" km", "", regex=False).astype(float)
)

# 2.4 - Nettoyer "Levy" : utilise "-" au lieu de NaN pour les valeurs manquantes
df["Levy"] = df["Levy"].replace("-", np.nan).astype(float)
df["Levy"] = df["Levy"].fillna(df["Levy"].median())

# 2.5 - Nettoyer "Engine volume" : parfois "2.0 Turbo" -> on sépare le chiffre du mot
df["Turbo"] = df["Engine volume"].astype(str).str.contains("Turbo").astype(int)
df["Engine volume"] = (
    df["Engine volume"].astype(str).str.replace(" Turbo", "", regex=False).astype(float)
)

# 2.6 - Nettoyer "Doors" : bug Excel classique, les plages ont été
#       transformées en fausses dates ("04-May" = en fait "2 à 4 portes")
doors_mapping = {
    "02-Mar": "2-3",
    "04-May": "4-5",
    ">5": "5+"
}
df["Doors"] = df["Doors"].replace(doors_mapping)

# 2.7 - Convertir "Leather interior" en 0/1
df["Leather interior"] = df["Leather interior"].map({"Yes": 1, "No": 0})

# 2.8 - Gérer les valeurs manquantes restantes
df = df.dropna(subset=["Price"])  # jamais de NaN sur la cible

for col in ["Prod. year", "Engine volume", "Mileage", "Cylinders", "Airbags"]:
    if df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(df[col].median())

for col in ["Manufacturer", "Category", "Fuel type", "Gear box type",
            "Drive wheels", "Doors", "Wheel", "Color"]:
    if df[col].isnull().sum() > 0:
        df[col] = df[col].fillna(df[col].mode()[0])

# 2.9 - Supprimer les valeurs aberrantes (outliers)
# Prix négatifs, nuls ou irréalistes -> ce dataset contient des prix à 0
# ou au contraire extrêmement élevés (voitures de luxe mal saisies)
df = df[df["Price"] > 100]

df = df[(df["Prod. year"] >= 1990) & (df["Prod. year"] <= 2026)]
df = df[df["Mileage"] >= 0]

# Outliers sur le prix avec la méthode IQR
Q1 = df["Price"].quantile(0.25)
Q3 = df["Price"].quantile(0.75)
IQR = Q3 - Q1
df = df[(df["Price"] >= Q1 - 1.5 * IQR) & (df["Price"] <= Q3 + 1.5 * IQR)]

print(f"\nNombre de lignes après nettoyage : {len(df)}")

# ============================================================
# ETAPE 3 : Feature engineering
# ============================================================

# Créer l'âge de la voiture
df["Car Age"] = 2026 - df["Prod. year"]
df = df.drop(columns=["Prod. year"])

# On retire "Model" : trop de valeurs uniques (centaines de modèles),
# ça exploserait le nombre de colonnes en one-hot encoding.
# "Manufacturer" suffit pour capter l'effet de la marque.
df = df.drop(columns=["Model"])

# Encoder les variables catégorielles restantes
df = pd.get_dummies(
    df,
    columns=["Manufacturer", "Category", "Fuel type", "Gear box type",
              "Drive wheels", "Doors", "Wheel", "Color"],
    drop_first=True
)

# ============================================================
# ETAPE 4 : Split train / test
# ============================================================
X = df.drop(columns=["Price"])
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================================================
# ETAPE 5 : Normalisation (utile pour la régression linéaire)
# ============================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================================
# ETAPE 6 et 7 : Entraînement + Évaluation, trackés avec MLflow
# ============================================================
def evaluate(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"\n--- {name} ---")
    print(f"MAE  : {mae:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R²   : {r2:.4f}")
    return mae, rmse, r2

# ---- Run 1 : Régression Linéaire (baseline) ----
with mlflow.start_run(run_name="linear_regression"):
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    pred_lr = lr.predict(X_test_scaled)
    mae, rmse, r2 = evaluate("Régression Linéaire", y_test, pred_lr)

    mlflow.log_param("model_type", "LinearRegression")
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("r2", r2)
    mlflow.sklearn.log_model(lr, "model")

# ---- Run 2 : Random Forest ----
n_estimators = 200

with mlflow.start_run(run_name="random_forest"):
    rf = RandomForestRegressor(n_estimators=n_estimators, random_state=42)
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)
    mae, rmse, r2 = evaluate("Random Forest", y_test, pred_rf)

    mlflow.log_param("model_type", "RandomForestRegressor")
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_metric("mae", mae)
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("r2", r2)
    mlflow.sklearn.log_model(rf, "model")

# ============================================================
# ETAPE 8 : Sauvegarde du modèle pour le reste du pipeline (Model.pkl)
# ============================================================
# On garde ce pickle "manuel" en plus de MLflow car c'est ce fichier
# que FastAPI et predict.py iront charger directement.
with open("model.pkl", "wb") as f:
    pickle.dump(rf, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("columns.pkl", "wb") as f:
    pickle.dump(list(X.columns), f)

print("\nModèle, scaler et colonnes sauvegardés avec succès !")
print("Lance 'mlflow ui' dans ton terminal pour voir tes expériences.")
