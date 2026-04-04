# CNN CIFAR-10 — Déploiement Flask

Interface web de déploiement d'un réseau de neurones convolutionnel (CNN)
entraîné sur le dataset CIFAR-10.

---

## Structure du projet

```
projet/
├── app.py                     # API Flask (point d'entrée)
├── train.py                   # Module d'entraînement
├── evaluate.py                # Module d'évaluation complète
├── requirements.txt           # Dépendances Python
├── models/
│   ├── __init__.py
│   └── cnn_model.py           # Architecture CNN (CustomCNN)
├── utils/
│   ├── __init__.py
│   └── data_loader.py         # Chargement CIFAR-10
├── templates/
│   └── index.html             # Interface web (HTML/CSS/JS)
└── outputs/                   # Fichiers générés (auto-créé)
    ├── best_model.h5
    ├── final_model.keras
    ├── training_history.json
    ├── loss_curve.png
    ├── accuracy_curve.png
    ├── confusion_matrix.png
    └── per_class_f1.png
```

---

## Installation

```bash
# 1. Créer un environnement virtuel
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows

# 2. Installer les dépendances
pip install -r requirements.txt
```

---

## Lancement

```bash
python app.py
```

Puis ouvrir **http://localhost:5000** dans votre navigateur.

---

## Utilisation de l'interface

| Section        | Description |
|----------------|-------------|
| **Métriques**  | Cartes récapitulatives : Accuracy, Loss, F1 pondéré, F1 macro |
| **Entraînement** | Configurer epochs / batch / patience → Lancer → Suivre en temps réel |
| **Évaluation** | Charger le modèle → Générer matrice de confusion, courbes, rapport |
| **Prédiction** | Uploader une image PNG/JPG → Obtenir la classe + probabilités |

---

## API REST

| Méthode | Route                  | Description |
|---------|------------------------|-------------|
| GET     | `/api/status`          | État du serveur et du modèle |
| POST    | `/api/train`           | Lancer l'entraînement |
| GET     | `/api/train/progress`  | Progression en temps réel |
| GET     | `/api/evaluate`        | Évaluation complète |
| POST    | `/api/predict`         | Prédire une image |

---

## Variables d'environnement

```bash
FLASK_PORT=5000       # Port d'écoute (défaut : 5000)
FLASK_DEBUG=1         # Mode debug   (défaut : activé)
```

---

## Exécution standalone (sans Flask)

```bash
# Entraînement seul
python train.py

# Évaluation seule
python evaluate.py
```
# CNN-LSTM
