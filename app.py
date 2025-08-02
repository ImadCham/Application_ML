import streamlit as st
import pandas as pd
import os
import pickle
from sklearn.preprocessing import StandardScaler, MinMaxScaler, Normalizer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import classification_report, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Configuration de l'interface
st.set_page_config(layout="wide")
st.title("Application Machine Learning : Classification & Régression")

# Initialisation des variables globales
modeles_entrainés = {}
colonnes_entree = []

# Fonction pour normaliser
def normaliser_donnees(x, methode):
    if methode == "StandardScaler":
        normaliseur = StandardScaler()
    elif methode == "MinMaxScaler":
        normaliseur = MinMaxScaler()
    elif methode == "Normalizer":
        normaliseur = Normalizer()
    else:
        return x, None
    x_transforme = normaliseur.fit_transform(x)
    return x_transforme, normaliseur

# Menu de gauche
menu = st.sidebar.selectbox("Menu", ["Apprentissage ML", "Prédiction"])

# Onglet Apprentissage
if menu == "Apprentissage ML":
    fichier = st.sidebar.file_uploader("Téléverser un fichier CSV", type=["csv"])
    if fichier is not None:
        donnees = pd.read_csv(fichier)
        st.subheader("Aperçu des données :")
        st.dataframe(donnees.head())

        liste_colonnes = donnees.columns.tolist()
        tache = st.sidebar.selectbox("Tâche ML", ["Classification", "Régression"])
        cible = st.sidebar.selectbox("Sélectionner la variable cible", liste_colonnes)
        methode_norm = st.sidebar.selectbox("Méthode de normalisation", ["Aucune", "StandardScaler", "MinMaxScaler", "Normalizer"])

        if st.sidebar.button("Lancer l'entraînement"):
            y = donnees[cible]
            X = donnees.drop(columns=[cible])
            X, normaliseur = normaliser_donnees(X, methode_norm)

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

            if tache == "Classification":
                modeles = {
                    "Régression Logistique": LogisticRegression(),
                    "Arbre Décisionnel": DecisionTreeClassifier(),
                    "Forêt Aléatoire": RandomForestClassifier(),
                    "K-Plus Proches Voisins": KNeighborsClassifier()
                }
            else:
                modeles = {
                    "Régression Linéaire": LinearRegression(),
                    "Arbre Régression": DecisionTreeRegressor(),
                    "Forêt Régression": RandomForestRegressor(),
                    "KNN Régression": KNeighborsRegressor()
                }

            performances = []
            for nom, modele in modeles.items():
                modele.fit(X_train, y_train)
                y_pred = modele.predict(X_test)

                # Enregistrement du modèle
                if not os.path.exists("modeles"):
                    os.makedirs("modeles")
                chemin_modele = f"modeles/{nom.replace(' ', '_')}.pkl"
                with open(chemin_modele, "wb") as f:
                    pickle.dump((modele, normaliseur), f)

                if tache == "Classification":
                    rapport = classification_report(y_test, y_pred, output_dict=True)
                    f1 = rapport['weighted avg']['f1-score']
                    performances.append((nom, f1))
                else:
                    mae = mean_absolute_error(y_test, y_pred)
                    mse = mean_squared_error(y_test, y_pred)
                    r2 = r2_score(y_test, y_pred)
                    performances.append((nom, mae, mse, r2))

            st.subheader("Résultats des modèles :")
            if tache == "Classification":
                df_perf = pd.DataFrame(performances, columns=["Modèle", "F1-Score"])
            else:
                df_perf = pd.DataFrame(performances, columns=["Modèle", "MAE", "MSE", "R²"])
            st.dataframe(df_perf)

            colonnes_entree.clear()
            colonnes_entree.extend(X_train.shape[1] * ["Entrée"])

# Onglet Prédiction
elif menu == "Prédiction":
    st.subheader("Interface de Prédiction")

    if not os.path.exists("modeles") or not os.listdir("modeles"):
        st.warning("Aucun modèle chargé. Veuillez d'abord entraîner les modèles.")
    else:
        liste_modeles = os.listdir("modeles")
        nom_modele = st.selectbox("Choisir un modèle", liste_modeles)

        with open(f"modeles/{nom_modele}", "rb") as f:
            modele, normaliseur = pickle.load(f)

        nb_valeurs = modele.n_features_in_
        valeurs = []

        for i in range(nb_valeurs):
            valeur = st.number_input(f"Valeur {i + 1}")
            valeurs.append(valeur)

        if st.button("Prédire"):
            entree = [valeurs]
            if normaliseur is not None:
                entree = normaliseur.transform(entree)

            prediction = modele.predict(entree)
            st.success(f"Résultat de la prédiction : {prediction[0]}")
