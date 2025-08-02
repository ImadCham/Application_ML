
# 🧠 Application Machine Learning : Classification & Régression

Cette application développée avec **Streamlit** permet d'explorer des modèles d'apprentissage supervisé pour la **prédiction** à l'aide de jeux de données numériques. Elle inclut des modèles de **classification** et de **régression**, entraînés à partir de jeux de données comme *pima.csv*.

---

## 📂 Structure du projet

```
Application_ML/
│
├── app.py                       # Application principale Streamlit
├── README.md                    # Fichier de présentation
│
├── modeles/                     # Modèles .pkl sauvegardés
│   ├── Régression_Linéaire.pkl
│   ├── Arbre_Régression.pkl
│   ├── Forêt_Régression.pkl
│   ├── KNN_Régression.pkl
│   ├── Régression_Logistique.pkl
│   ├── Arbre_Décisionnel.pkl
│   ├── Forêt_Aléatoire.pkl
│   └── K-Plus_Proches_Voisins.pkl
└──
```

---

## ⚙️ Fonctionnalités

- Sélection de modèles de régression ou de classification
- Interface utilisateur en français
- Entrée manuelle des valeurs d'entrée (jusqu'à 8 variables)
- Affichage du résultat de la prédiction
- Compatibilité avec des modèles sauvegardés (`.pkl`)

---

## 📦 Prérequis

Avant d'exécuter l'application, installez les dépendances nécessaires :

```bash
pip install streamlit scikit-learn pandas
```

---

## 🚀 Lancer l'application

Dans un terminal (dans le dossier du projet), lancez :

```bash
streamlit run app.py
```

Puis ouvrez votre navigateur à l’adresse :  
[http://localhost:8501](http://localhost:8501)

---

## 🗂️ Description des modèles

| Modèle                        | Type          |
|------------------------------|---------------|
| Régression_Linéaire.pkl      | Régression    |
| Arbre_Régression.pkl         | Régression    |
| Forêt_Régression.pkl         | Régression    |
| KNN_Régression.pkl           | Régression    |
| Régression_Logistique.pkl    | Classification|
| Arbre_Décisionnel.pkl        | Classification|
| Forêt_Aléatoire.pkl          | Classification|
| K-Plus_Proches_Voisins.pkl   | Classification|

---

## 📌 Exemple de prédiction

Exemple pour le modèle `Régression_Logistique.pkl` avec `pima.csv` :

- Valeur 1 : 6  
- Valeur 2 : 148  
- Valeur 3 : 72  
- Valeur 4 : 35  
- Valeur 5 : 0  
- Valeur 6 : 33.6  
- Valeur 7 : 0.63  
- Valeur 8 : 50  

Résultat possible : **1.0** (indique que la personne est diabétique)

---

## 🙌 Remarques

- Les modèles `.pkl` doivent être présents dans le dossier `modeles/`
- L’application ne fonctionne qu’avec des modèles entraînés avec `scikit-learn`
- Assurez-vous que les modèles attendent **8 variables d’entrée**

---

## 👨‍💻 Auteur

Projet développé dans le cadre d’un laboratoire de machine learning avec Streamlit.

---

## 📝 Licence

Ce projet est à but pédagogique. Libre d’utilisation et de modification.
