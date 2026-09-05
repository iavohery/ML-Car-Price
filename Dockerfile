# Image de base légère avec Python déjà installé
FROM python:3.11-slim

# Dossier de travail à l'intérieur du conteneur
WORKDIR /app

# On copie d'abord requirements.txt seul (et pas tout le code) pour profiter
# du cache Docker : si le code change mais pas les dépendances, Docker ne
# réinstalle pas tout à chaque build, ce qui accélère beaucoup les rebuilds
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Maintenant on copie le reste du code (API + fichiers du modèle)
# Chemins préfixés par src/ car le contexte de build est la racine du projet
COPY src/main.py .
COPY src/model.pkl .
COPY src/scaler.pkl .
COPY src/columns.pkl .
COPY src/model_metrics.json .

# Port sur lequel l'API va écouter à l'intérieur du conteneur
EXPOSE 8000

# Commande lancée au démarrage du conteneur
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
