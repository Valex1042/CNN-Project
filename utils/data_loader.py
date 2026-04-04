"""
Utilitaire de chargement et prétraitement des données CIFAR-10.
=========================================================
Ce module gère le chargement, la normalisation et la mise à
disposition du dataset CIFAR-10 pour l'entraînement et l'évaluation.

Pour adapter à un autre dataset, modifiez :
    - load_data()  → remplacer tf.keras.datasets.cifar10
    - CLASSES      → noms des nouvelles classes
    - INPUT_SHAPE  → dimensions des images du nouveau dataset
"""

import numpy as np
import tensorflow as tf
from typing import Tuple


# ============================================================
# Constantes du dataset CIFAR-10
# Modifier ici pour adapter à un autre jeu de données
# ============================================================

CLASSES: list = [
    "airplane",    # 0 — Avion
    "automobile",  # 1 — Voiture
    "bird",        # 2 — Oiseau
    "cat",         # 3 — Chat
    "deer",        # 4 — Cerf
    "dog",         # 5 — Chien
    "frog",        # 6 — Grenouille
    "horse",       # 7 — Cheval
    "ship",        # 8 — Bateau
    "truck"        # 9 — Camion
]

NUM_CLASSES: int   = len(CLASSES)        # Nombre total de classes
INPUT_SHAPE: tuple = (32, 32, 3)         # Dimensions (H, W, Canaux)
PIXEL_MAX:   float = 255.0               # Valeur maximale d'un pixel brut


def load_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Charge et normalise le dataset CIFAR-10.

    Les pixels sont ramenés dans l'intervalle [0, 1] (float32)
    pour améliorer la convergence du réseau de neurones.

    Retourne
    --------
    x_train : np.ndarray, shape (50000, 32, 32, 3), dtype float32
        Images d'entraînement normalisées.
    y_train : np.ndarray, shape (50000, 1), dtype uint8
        Labels d'entraînement (entiers 0–9).
    x_test  : np.ndarray, shape (10000, 32, 32, 3), dtype float32
        Images de test normalisées.
    y_test  : np.ndarray, shape (10000, 1), dtype uint8
        Labels de test (entiers 0–9).
    """
    # ---------------------------------------------------------
    # Chargement brut depuis Keras (téléchargement automatique)
    # Remplacer cette ligne pour utiliser un autre dataset
    # ---------------------------------------------------------
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

    # ---------------------------------------------------------
    # Normalisation : [0, 255] → [0.0, 1.0]
    # float32 pour compatibilité avec TensorFlow GPU/CPU
    # ---------------------------------------------------------
    x_train = x_train.astype(np.float32) / PIXEL_MAX
    x_test  = x_test.astype(np.float32)  / PIXEL_MAX

    return x_train, y_train, x_test, y_test


def get_class_names() -> list:
    """
    Retourne la liste ordonnée des noms de classes.

    L'indice dans la liste correspond à l'entier label du dataset.
    Exemple : get_class_names()[3] == "cat"

    Retourne
    --------
    list[str] : Noms des classes CIFAR-10.
    """
    return CLASSES


def get_num_classes() -> int:
    """Retourne le nombre de classes du dataset."""
    return NUM_CLASSES


def get_input_shape() -> tuple:
    """Retourne la forme (H, W, C) des images du dataset."""
    return INPUT_SHAPE
