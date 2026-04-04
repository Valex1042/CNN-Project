"""
Architecture du réseau de neurones convolutionnel (CNN) — CIFAR-10.
===================================================================
Ce module définit la classe CustomCNN, un réseau à 3 blocs
convolutionnels avec BatchNormalization, augmentation des données
et régularisation par Dropout.

Pour modifier l'architecture, ajustez les valeurs de MODEL_CONFIG.
Pour changer le nombre de classes, modifiez "num_classes".
"""

import tensorflow as tf
from typing import Optional


# ============================================================
# Configuration de l'architecture du modèle
# Toutes les valeurs modifiables sont centralisées ici
# ============================================================

MODEL_CONFIG: dict = {
    # --- Couches convolutionnelles ---
    "filters":       [32, 64, 128],   # Nombre de filtres par bloc (3 blocs)
    "kernel_size":   (3, 3),          # Taille du noyau de convolution
    "pool_size":     (2, 2),          # Taille du max-pooling
    "padding":       "same",          # Padding 'same' conserve les dimensions

    # --- Couche de classification ---
    "dense_units":   256,             # Neurones de la couche dense cachée
    "dropout_rate":  0.5,             # Taux de dropout (0 = désactivé, max 1)
    "num_classes":   10,              # Nombre de classes en sortie

    # --- Augmentation des données ---
    "aug_flip":      "horizontal",    # Direction du flip aléatoire
    "aug_rotation":  0.1,             # Amplitude de rotation (fraction de 2π)
}


class CustomCNN(tf.keras.Model):
    """
    CNN personnalisé à 3 blocs convolutionnels pour la classification.

    Architecture détaillée
    ----------------------
    ┌─────────────────────────────────────────────────────────┐
    │  Data Augmentation (flip + rotation) — Train seulement  │
    ├──────────────────────────────────┬──────────────────────┤
    │ BLOC 1 │ Conv2D(32) → BN → ReLU → MaxPool(2×2)         │
    │ BLOC 2 │ Conv2D(64) → BN → ReLU → MaxPool(2×2)         │
    │ BLOC 3 │ Conv2D(128)→ BN → ReLU → MaxPool(2×2)         │
    ├──────────────────────────────────┴──────────────────────┤
    │  Flatten → Dense(256, ReLU) → Dropout(0.5)              │
    │  → Dense(10, Softmax)                                   │
    └─────────────────────────────────────────────────────────┘

    Paramètres
    ----------
    config : dict, optionnel
        Override de MODEL_CONFIG. Passer un dict partiel pour
        ne modifier que certains hyperparamètres.
    """

    def __init__(self, config: Optional[dict] = None) -> None:
        super(CustomCNN, self).__init__(name="CustomCNN")

        # Fusion de la config par défaut avec les overrides éventuels
        cfg = {**MODEL_CONFIG, **(config or {})}

        # ---------------------------------------------------------
        # MODULE D'AUGMENTATION DES DONNÉES
        # Appliqué uniquement lors de l'entraînement (training=True)
        # Modifier ici pour ajouter d'autres transformations
        # ---------------------------------------------------------
        self.augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip(cfg["aug_flip"]),
            tf.keras.layers.RandomRotation(cfg["aug_rotation"]),
        ], name="augmentation")

        # ---------------------------------------------------------
        # BLOC CONVOLUTIONNEL 1
        # Détecte les caractéristiques bas niveau (contours, textures)
        # ---------------------------------------------------------
        self.conv1 = tf.keras.layers.Conv2D(
            filters     = cfg["filters"][0],
            kernel_size = cfg["kernel_size"],
            padding     = cfg["padding"],
            name        = "conv1"
        )
        self.bn1   = tf.keras.layers.BatchNormalization(name="bn1")
        self.act1  = tf.keras.layers.Activation("relu",  name="act1")
        self.pool1 = tf.keras.layers.MaxPooling2D(cfg["pool_size"], name="pool1")

        # ---------------------------------------------------------
        # BLOC CONVOLUTIONNEL 2
        # Détecte les caractéristiques de niveau intermédiaire
        # ---------------------------------------------------------
        self.conv2 = tf.keras.layers.Conv2D(
            filters     = cfg["filters"][1],
            kernel_size = cfg["kernel_size"],
            padding     = cfg["padding"],
            name        = "conv2"
        )
        self.bn2   = tf.keras.layers.BatchNormalization(name="bn2")
        self.act2  = tf.keras.layers.Activation("relu",  name="act2")
        self.pool2 = tf.keras.layers.MaxPooling2D(cfg["pool_size"], name="pool2")

        # ---------------------------------------------------------
        # BLOC CONVOLUTIONNEL 3
        # Détecte les caractéristiques haut niveau (formes, objets)
        # ---------------------------------------------------------
        self.conv3 = tf.keras.layers.Conv2D(
            filters     = cfg["filters"][2],
            kernel_size = cfg["kernel_size"],
            padding     = cfg["padding"],
            name        = "conv3"
        )
        self.bn3   = tf.keras.layers.BatchNormalization(name="bn3")
        self.act3  = tf.keras.layers.Activation("relu",  name="act3")
        self.pool3 = tf.keras.layers.MaxPooling2D(cfg["pool_size"], name="pool3")

        # ---------------------------------------------------------
        # TÊTE DE CLASSIFICATION
        # Convertit les feature maps en vecteur de probabilités
        # ---------------------------------------------------------
        self.flatten  = tf.keras.layers.Flatten(name="flatten")

        self.dense1   = tf.keras.layers.Dense(
            units      = cfg["dense_units"],
            activation = "relu",
            name       = "dense1"
        )
        self.dropout  = tf.keras.layers.Dropout(
            rate = cfg["dropout_rate"],
            name = "dropout"
        )
        self.out_layer = tf.keras.layers.Dense(
            units      = cfg["num_classes"],
            activation = "softmax",   # Softmax → probabilités normalisées
            name       = "output"
        )

        # Sauvegarde de la config pour sérialisation
        self._cfg = cfg

    # ----------------------------------------------------------
    def call(self, x: tf.Tensor, training: bool = False) -> tf.Tensor:
        """
        Passe avant (forward pass) du réseau.

        Paramètres
        ----------
        x        : tf.Tensor, shape (batch, 32, 32, 3)
            Batch d'images normalisées [0, 1].
        training : bool
            True pendant l'entraînement → active BN en mode train
            et Dropout. False en inférence.

        Retourne
        --------
        tf.Tensor, shape (batch, num_classes)
            Vecteur de probabilités par classe.
        """
        # Augmentation active uniquement en entraînement
        if training:
            x = self.augmentation(x, training=True)

        # ── Bloc 1 ──────────────────────────────────────────
        x = self.conv1(x)
        x = self.bn1(x, training=training)
        x = self.act1(x)
        x = self.pool1(x)

        # ── Bloc 2 ──────────────────────────────────────────
        x = self.conv2(x)
        x = self.bn2(x, training=training)
        x = self.act2(x)
        x = self.pool2(x)

        # ── Bloc 3 ──────────────────────────────────────────
        x = self.conv3(x)
        x = self.bn3(x, training=training)
        x = self.act3(x)
        x = self.pool3(x)

        # ── Classification ──────────────────────────────────
        x = self.flatten(x)
        x = self.dense1(x)
        x = self.dropout(x, training=training)
        return self.out_layer(x)

    # ----------------------------------------------------------
    def get_config(self) -> dict:
        """Sérialise la configuration pour sauvegarde/rechargement."""
        return {"config": self._cfg}
