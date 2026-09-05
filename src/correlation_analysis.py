"""
Analyse de corrélation entre les variables numériques du dataset,
à lancer AVANT l'entraînement pour explorer les données.

Usage :
    python correlation_analysis.py
"""

import pandas as pd
import matplotlib.pyplot as plt

from data_cleaning import full_cleaning_pipeline

# ============================================================
# 1. Charger et nettoyer les données (même pipeline que train.py)
# ============================================================
df = pd.read_csv("C:\\Iavohery_Luckael\\Dev_pro\\Model_car_price\\data\\car_price_prediction.csv")
df = df.drop_duplicates()
df = df.drop(columns=["ID"])
df = full_cleaning_pipeline(df, current_year=2026)

# ============================================================
# 2. Sélectionner uniquement les colonnes numériques
# ============================================================
# La corrélation ne se calcule que sur des nombres, pas sur du texte
# (Manufacturer, Category, etc. sont exclus ici)
numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
correlation_matrix = df[numeric_cols].corr()

print("=== Corrélation de chaque variable avec le Prix ===\n")
price_correlation = correlation_matrix["Price"].sort_values(ascending=False)
print(price_correlation)

# ============================================================
# 3. Repérer les variables faiblement corrélées avec le prix
# ============================================================
print("\n=== Variables faiblement corrélées avec Price (|corr| < 0.1) ===")
weak_corr = price_correlation[abs(price_correlation) < 0.1]
print(weak_corr if len(weak_corr) > 0 else "Aucune — toutes les variables ont un lien avec le prix.")

# ============================================================
# 4. Repérer la multicolinéarité (variables très corrélées ENTRE ELLES,
#    hors Price) — utile pour la régression linéaire notamment
# ============================================================
print("\n=== Paires de variables fortement corrélées entre elles (|corr| > 0.7, hors Price) ===")
found_multicollinearity = False
for i in range(len(numeric_cols)):
    for j in range(i + 1, len(numeric_cols)):
        col_i, col_j = numeric_cols[i], numeric_cols[j]
        if col_i == "Price" or col_j == "Price":
            continue
        corr_value = correlation_matrix.loc[col_i, col_j]
        if abs(corr_value) > 0.7:
            print(f"  {col_i} <-> {col_j} : {corr_value:.2f}")
            found_multicollinearity = True

if not found_multicollinearity:
    print("  Aucune paire fortement corrélée détectée.")

# ============================================================
# 5. Sauvegarder une heatmap visuelle
# ============================================================
plt.figure(figsize=(10, 8))
plt.imshow(correlation_matrix, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Corrélation")
plt.xticks(range(len(numeric_cols)), numeric_cols, rotation=90)
plt.yticks(range(len(numeric_cols)), numeric_cols)
plt.title("Matrice de corrélation")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
print("\nHeatmap sauvegardée dans correlation_heatmap.png")
