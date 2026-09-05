"""
Pipeline d'entraînement - Prédiction du prix des voitures
Dataset : Car Price Prediction Challenge (Kaggle)

Méthodologie :
    - Split Train (60%) / Validation (20%) / Test (20%)
    - Comparaison des modèles sur VALIDATION uniquement
    - Le TEST n'est utilisé qu'une seule fois, à la toute fin,
      pour donner un score honnête de performance réelle
"""

import json
import pickle

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import mlflow
import mlflow.sklearn

from data_cleaning import full_cleaning_pipeline

mlflow.set_experiment("car_price_prediction")

# ============================================================
# ETAPE 1 : Chargement des données
# ============================================================
df = pd.read_csv("C:\\Iavohery_Luckael\\Dev_pro\\Model_car_price\\data\\car_price_prediction.csv")

print("Aperçu du dataset :")
print(df.head())

# ============================================================
# ETAPE 2 : Nettoyage des données
# ============================================================
df = df.drop_duplicates()
df = df.drop(columns=["ID"])
df = full_cleaning_pipeline(df, current_year=2026)
print(f"\nNombre de lignes après nettoyage : {len(df)}")

# ============================================================
# ETAPE 3 : Feature engineering
# ============================================================
df = df.drop(columns=["Model"])  # trop de valeurs uniques

df = pd.get_dummies(
    df,
    columns=["Manufacturer", "Category", "Fuel type", "Gear box type",
              "Drive wheels", "Doors", "Wheel", "Color"],
    drop_first=True
)

# ============================================================
# ETAPE 4 : Split train (60%) / validation (20%) / test (20%)
# ============================================================
X = df.drop(columns=["Price"])
y = df["Price"]

X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42)

print(f"\nTrain      : {len(X_train)} lignes ({len(X_train)/len(X)*100:.0f}%)")
print(f"Validation : {len(X_val)} lignes ({len(X_val)/len(X)*100:.0f}%)")
print(f"Test       : {len(X_test)} lignes ({len(X_test)/len(X)*100:.0f}%)")

# ============================================================
# ETAPE 5 : Normalisation (utile pour la régression linéaire)
# ============================================================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)


def evaluate(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"\n--- {name} ---")
    print(f"MAE  : {mae:.2f}")
    print(f"RMSE : {rmse:.2f}")
    print(f"R²   : {r2:.4f}")
    return mae, rmse, r2


# ============================================================
# ETAPE 6 : Entraînement, évaluation SUR VALIDATION, tracking MLflow
# ============================================================

# ---- Run 1 : Régression Linéaire (baseline) ----
with mlflow.start_run(run_name="linear_regression"):
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    pred_lr_val = lr.predict(X_val_scaled)
    mae_lr, rmse_lr, r2_lr = evaluate("Régression Linéaire (validation)", y_val, pred_lr_val)

    mlflow.log_param("model_type", "LinearRegression")
    mlflow.log_metric("val_mae", mae_lr)
    mlflow.log_metric("val_rmse", rmse_lr)
    mlflow.log_metric("val_r2", r2_lr)
    mlflow.sklearn.log_model(lr, "model")

# ---- Run 2 : Random Forest ----
n_estimators = 200

with mlflow.start_run(run_name="random_forest"):
    rf = RandomForestRegressor(n_estimators=n_estimators, random_state=42)
    rf.fit(X_train, y_train)
    pred_rf_val = rf.predict(X_val)
    mae_rf, rmse_rf, r2_rf = evaluate("Random Forest (validation)", y_val, pred_rf_val)

    mlflow.log_param("model_type", "RandomForestRegressor")
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_metric("val_mae", mae_rf)
    mlflow.log_metric("val_rmse", rmse_rf)
    mlflow.log_metric("val_r2", r2_rf)
    mlflow.sklearn.log_model(rf, "model")

# ============================================================
# ETAPE 7 : Choix du meilleur modèle SUR LA VALIDATION (pas le test)
# ============================================================
if mae_rf < mae_lr:
    best_model = rf
    best_model_name = "Random Forest"
    X_test_final = X_test
else:
    best_model = lr
    best_model_name = "Régression Linéaire"
    X_test_final = X_test_scaled

print(f"\nMeilleur modèle (choisi sur validation) : {best_model_name}")

# ============================================================
# ETAPE 8 : Évaluation FINALE et UNIQUE sur le test set
# ============================================================
pred_final = best_model.predict(X_test_final)
mae_final, rmse_final, r2_final = evaluate(f"{best_model_name} (TEST FINAL)", y_test, pred_final)

with mlflow.start_run(run_name="final_test_evaluation"):
    mlflow.log_param("chosen_model", best_model_name)
    mlflow.log_metric("test_mae", mae_final)
    mlflow.log_metric("test_rmse", rmse_final)
    mlflow.log_metric("test_r2", r2_final)

# ============================================================
# ETAPE 9 : Sauvegarde du modèle + métriques (pour l'API/l'UI)
# ============================================================
with open("model.pkl", "wb") as f:
    pickle.dump(best_model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

with open("columns.pkl", "wb") as f:
    pickle.dump(list(X.columns), f)

# Métriques sauvegardées en JSON, lisibles par l'API pour affichage
# transparent à l'utilisateur ("ce modèle a été testé sur N voitures
# jamais vues, avec une marge d'erreur moyenne de X€")
model_metrics = {
    "model_name": best_model_name,
    "test_mae": round(float(mae_final), 2),
    "test_rmse": round(float(rmse_final), 2),
    "test_r2": round(float(r2_final), 4),
    "n_test_samples": len(X_test),
    "n_train_samples": len(X_train),
}
with open("model_metrics.json", "w") as f:
    json.dump(model_metrics, f, indent=2)

print("\nModèle, scaler, colonnes et métriques sauvegardés avec succès !")
print("Lance 'mlflow ui' dans ton terminal pour voir tes expériences.")
