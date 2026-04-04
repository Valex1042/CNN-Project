"""
Module d'entraînement du modèle CNN sur CIFAR-10.
=================================================
Peut être exécuté directement (python train.py) ou importé
comme module par l'API Flask (from train import train_model).

Sorties générées dans outputs/ :
    - best_model.h5           → meilleur modèle (checkpoint)
    - final_model.keras       → modèle final complet
    - training_history.json   → historique sérialisé (JSON)
    - loss_curve.png          → courbe de perte
    - accuracy_curve.png      → courbe de précision
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")          # Backend non-interactif (compatible serveur)
import matplotlib.pyplot as plt
import tensorflow as tf

from datetime import datetime
from typing import Any, Callable, Dict, Optional

from utils.data_loader import load_data
from models.cnn_model import CustomCNN


# ============================================================
# Configuration d'entraînement par défaut
# Toutes les valeurs modifiables sont centralisées ici
# ============================================================

TRAIN_CONFIG: dict = {
    # --- Hyperparamètres ---
    "epochs":         50,        # Nombre max d'époques
    "batch_size":     64,        # Taille du mini-batch
    "learning_rate":  1e-3,      # Taux d'apprentissage Adam

    # --- EarlyStopping ---
    "patience":       5,         # Stoppe si val_loss ne s'améliore pas

    # --- Chemins de sortie ---
    "output_dir":         "outputs",
    "model_checkpoint":   "best_model.h5",
    "final_model":        "final_model.keras",
    "history_file":       "training_history.json",
}


# ============================================================
# Fonctions de visualisation
# ============================================================

def _plot_training_curves(history: dict, output_dir: str) -> Dict[str, str]:
    """
    Génère les courbes d'entraînement (Loss et Accuracy) et les sauvegarde.

    Paramètres
    ----------
    history    : dict
        Dictionnaire Keras history.history
        (clés : 'loss', 'val_loss', 'accuracy', 'val_accuracy').
    output_dir : str
        Dossier de destination des images.

    Retourne
    --------
    dict avec les clés 'loss_curve' et 'accuracy_curve'
    pointant vers les chemins des fichiers PNG générés.
    """
    paths = {}

    # ── Courbe de perte ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["loss"],     label="Entraînement", color="#1565C0", linewidth=2)
    ax.plot(history["val_loss"], label="Validation",   color="#E53935", linewidth=2, linestyle="--")
    ax.set_title("Courbe de Perte (Loss)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Époque")
    ax.set_ylabel("Perte")
    ax.legend(framealpha=0.9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    loss_path = os.path.join(output_dir, "loss_curve.png")
    fig.savefig(loss_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    paths["loss_curve"] = loss_path

    # ── Courbe de précision ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["accuracy"],     label="Entraînement", color="#1565C0", linewidth=2)
    ax.plot(history["val_accuracy"], label="Validation",   color="#E53935", linewidth=2, linestyle="--")
    ax.set_title("Courbe de Précision (Accuracy)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Époque")
    ax.set_ylabel("Précision")
    ax.legend(framealpha=0.9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    acc_path = os.path.join(output_dir, "accuracy_curve.png")
    fig.savefig(acc_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    paths["accuracy_curve"] = acc_path

    return paths


# ============================================================
# Fonction principale d'entraînement
# ============================================================

def train_model(
    config:          Optional[dict]             = None,
    status_callback: Optional[Callable[[str], None]] = None
) -> Dict[str, Any]:
    """
    Entraîne le modèle CNN et retourne un dictionnaire de résultats complets.

    Paramètres
    ----------
    config : dict, optionnel
        Override partiel ou total de TRAIN_CONFIG.
        Exemple : {"epochs": 10, "batch_size": 32}
    status_callback : callable(str) → None, optionnel
        Fonction appelée à chaque étape importante pour
        transmettre la progression en temps réel (ex. Flask SSE).

    Retourne
    --------
    dict avec les clés suivantes :
        success      (bool)   : True si l'entraînement s'est bien passé.
        accuracy     (float)  : Précision sur validation (dernière époque).
        loss         (float)  : Perte sur validation (dernière époque).
        best_accuracy(float)  : Meilleure précision atteinte.
        epochs_run   (int)    : Nombre d'époques réellement effectuées.
        history      (dict)   : Historique complet (toutes les métriques).
        plot_paths   (dict)   : Chemins des courbes générées.
        model_path   (str)    : Chemin du meilleur checkpoint.
        timestamp    (str)    : Horodatage ISO 8601.
        error        (str)    : Message d'erreur (si success == False).
    """
    # Fusion config par défaut + overrides
    cfg = {**TRAIN_CONFIG, **(config or {})}

    # Création du dossier de sortie si absent
    os.makedirs(cfg["output_dir"], exist_ok=True)

    def _log(msg: str) -> None:
        """Affiche dans la console et transmet au callback si fourni."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        line = f"[{timestamp}] {msg}"
        print(line)
        if status_callback:
            status_callback(msg)

    try:
        # ── Étape 1 : Chargement des données ─────────────────
        _log("📂 Chargement du dataset CIFAR-10...")
        x_train, y_train, x_test, y_test = load_data()
        _log(f"✔ Données prêtes — Train: {len(x_train):,} | Test: {len(x_test):,} images")

        # ── Étape 2 : Construction du modèle ──────────────────
        _log("🔧 Construction du modèle CNN...")
        model = CustomCNN()
        # Passe factice pour initialiser les poids (requis avant load_weights)
        model(tf.random.normal((1, 32, 32, 3)))
        total_params = model.count_params()
        _log(f"✔ Modèle créé — {total_params:,} paramètres entraînables")

        # ── Étape 3 : Compilation ─────────────────────────────
        optimizer = tf.keras.optimizers.Adam(
            learning_rate=cfg["learning_rate"]
        )
        model.compile(
            optimizer = optimizer,
            loss      = "sparse_categorical_crossentropy",
            metrics   = ["accuracy"]
        )

        # ── Étape 4 : Callbacks ───────────────────────────────
        model_path = os.path.join(cfg["output_dir"], cfg["model_checkpoint"])

        # EarlyStopping — évite le surapprentissage
        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor            = "val_loss",
            patience           = cfg["patience"],
            restore_best_weights = True,
            verbose            = 1
        )

        # ModelCheckpoint — sauvegarde uniquement si amélioration
        checkpoint = tf.keras.callbacks.ModelCheckpoint(
            filepath       = model_path,
            monitor        = "val_loss",
            save_best_only = True,
            verbose        = 1
        )

        # ── Étape 5 : Entraînement ────────────────────────────
        _log(f"🚀 Démarrage de l'entraînement ({cfg['epochs']} époques max, batch={cfg['batch_size']})...")
        history_obj = model.fit(
            x_train, y_train,
            validation_data = (x_test, y_test),
            epochs          = cfg["epochs"],
            batch_size      = cfg["batch_size"],
            callbacks       = [early_stop, checkpoint],
            verbose         = 1
        )
        history    = history_obj.history
        epochs_run = len(history["loss"])
        _log(f"✔ Entraînement terminé en {epochs_run} époques")

        # ── Étape 6 : Sauvegarde du modèle final ──────────────
        final_path = os.path.join(cfg["output_dir"], cfg["final_model"])
        model.save(final_path)
        _log(f"💾 Modèle final sauvegardé → {final_path}")

        # ── Étape 7 : Courbes d'entraînement ──────────────────
        _log("📊 Génération des courbes d'entraînement...")
        # Conversion numpy→float pour sérialisation JSON
        history_serializable = {
            k: [float(v) for v in vals]
            for k, vals in history.items()
        }
        plot_paths = _plot_training_curves(history_serializable, cfg["output_dir"])
        _log(f"✔ Courbes générées → {cfg['output_dir']}/")

        # ── Étape 8 : Sauvegarde de l'historique JSON ─────────
        history_path = os.path.join(cfg["output_dir"], cfg["history_file"])
        with open(history_path, "w", encoding="utf-8") as fh:
            json.dump(history_serializable, fh, indent=2, ensure_ascii=False)
        _log(f"💾 Historique sauvegardé → {history_path}")

        # Métriques récapitulatives
        final_acc  = float(history["val_accuracy"][-1])
        final_loss = float(history["val_loss"][-1])
        best_acc   = float(max(history["val_accuracy"]))
        _log(f"📈 Précision finale (val) : {final_acc:.4f} | Meilleure : {best_acc:.4f}")

        return {
            "success":       True,
            "accuracy":      round(final_acc,  4),
            "loss":          round(final_loss, 4),
            "best_accuracy": round(best_acc,   4),
            "epochs_run":    epochs_run,
            "history":       history_serializable,
            "plot_paths":    plot_paths,
            "model_path":    model_path,
            "timestamp":     datetime.now().isoformat(),
        }

    except Exception as exc:
        import traceback
        err = traceback.format_exc()
        _log(f"❌ ERREUR : {err}")
        return {"success": False, "error": str(exc)}


# ============================================================
# Point d'entrée — Exécution directe (python train.py)
# ============================================================
if __name__ == "__main__":
    results = train_model()
    if results["success"]:
        print("\n" + "=" * 50)
        print("  ✅  ENTRAÎNEMENT RÉUSSI")
        print("=" * 50)
        print(f"  Précision validation : {results['accuracy']:.4f}")
        print(f"  Perte validation     : {results['loss']:.4f}")
        print(f"  Meilleure précision  : {results['best_accuracy']:.4f}")
        print(f"  Époques effectuées   : {results['epochs_run']}")
        print(f"  Modèle sauvegardé    : {results['model_path']}")
    else:
        print(f"\n    ERREUR : {results['error']}")
