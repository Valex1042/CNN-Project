"""
Module d'évaluation complète du modèle CNN.
===========================================
Fournit la fonction evaluate_model() qui retourne un dict JSON-
sérialisable contenant toutes les métriques et les visualisations
encodées en base64 (prêtes à être servies par l'API Flask).

Métriques calculées :
    - Accuracy et Loss globales (Keras)
    - Precision, Recall, F1-score par classe (sklearn)
    - Matrice de confusion normalisée (PNG base64)
    - Graphique F1-score par classe (PNG base64)
    - Courbes d'entraînement (si historique disponible)

Utilisations :
    python evaluate.py                    → exécution standalone
    from evaluate import evaluate_model   → import par app.py
"""

import io
import os
import json
import base64
import numpy as np
import matplotlib
matplotlib.use("Agg")          # Backend non-interactif (compatible serveur)
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from datetime import datetime
from typing import Any, Dict, Optional
from sklearn.metrics import confusion_matrix, classification_report

from utils.data_loader import load_data, get_class_names
from models.cnn_model import CustomCNN


# ============================================================
# Configuration de l'évaluation
# ============================================================

EVAL_CONFIG: dict = {
    "model_path": "outputs/best_model.h5",  # Chemin du checkpoint
    "output_dir": "outputs",                 # Dossier pour les PNG
    "batch_size": 64,                        # Taille de batch pour predict()
}


# ============================================================
# Utilitaires de visualisation
# ============================================================

def _fig_to_base64(fig: plt.Figure) -> str:
    """
    Sérialise une figure Matplotlib en chaîne base64 PNG.
    Permet d'envoyer les graphiques via l'API REST sans écrire de fichier.

    Paramètres
    ----------
    fig : plt.Figure — Figure Matplotlib à encoder.

    Retourne
    --------
    str — Chaîne base64 PNG (à inclure dans data:image/png;base64,…).
    """
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("utf-8")
    buf.close()
    return b64


def _plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list,
    output_dir: str
) -> Dict[str, str]:
    """
    Génère la matrice de confusion normalisée et la sauvegarde.

    La normalisation (ligne par ligne) affiche le taux de bonne
    classification par classe, indépendamment du déséquilibre éventuel.

    Paramètres
    ----------
    cm          : np.ndarray, shape (n_classes, n_classes)
        Matrice de confusion brute (sklearn.metrics.confusion_matrix).
    class_names : list[str] — Noms ordonnés des classes.
    output_dir  : str       — Dossier de sauvegarde du PNG.

    Retourne
    --------
    dict avec les clés :
        'path'   : chemin du fichier PNG sauvegardé.
        'base64' : encodage base64 du PNG.
    """
    # Normalisation par ligne (vraies classes)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm  = np.where(row_sums > 0, cm.astype(float) / row_sums, 0.0)

    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(
        cm_norm,
        annot       = True,
        fmt         = ".2f",
        cmap        = "Blues",
        xticklabels = class_names,
        yticklabels = class_names,
        ax          = ax,
        linewidths  = 0.5,
        linecolor   = "white",
        cbar_kws    = {"shrink": 0.8},
        vmin        = 0, vmax = 1
    )
    ax.set_title(
        "Matrice de Confusion (Normalisée)",
        fontsize=15, fontweight="bold", pad=18
    )
    ax.set_ylabel("Vraie classe",   fontsize=12)
    ax.set_xlabel("Classe prédite", fontsize=12)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0,  fontsize=9)
    plt.tight_layout()

    path = os.path.join(output_dir, "confusion_matrix.png")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    b64 = _fig_to_base64(fig)
    plt.close(fig)
    return {"path": path, "base64": b64}


def _plot_f1_per_class(
    report: dict,
    class_names: list,
    output_dir: str
) -> Dict[str, str]:
    """
    Génère un graphique en barres des F1-scores par classe.

    Les barres en rouge signalent les classes sous le seuil 0.70 ;
    les barres en bleu indiquent une bonne performance.

    Paramètres
    ----------
    report      : dict — Sortie de classification_report(output_dict=True).
    class_names : list[str] — Noms des classes.
    output_dir  : str       — Dossier de sauvegarde du PNG.

    Retourne
    --------
    dict avec les clés 'path' et 'base64'.
    """
    # Extraction des F1-scores dans l'ordre des classes
    f1_scores = [report[name]["f1-score"] for name in class_names]

    colors = ["#E53935" if s < 0.70 else "#1565C0" for s in f1_scores]

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = ax.bar(
        class_names, f1_scores,
        color=colors, edgecolor="white", linewidth=0.8,
        width=0.65
    )

    # Annotation des valeurs au-dessus de chaque barre
    for bar, score in zip(bars, f1_scores):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.012,
            f"{score:.2f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold"
        )

    # Ligne de seuil à 0.70
    ax.axhline(y=0.70, color="#E53935", linestyle="--",
               alpha=0.6, linewidth=1.4, label="Seuil recommandé (0.70)")

    ax.set_title("F1-Score par Classe", fontsize=14, fontweight="bold")
    ax.set_xlabel("Classe",    fontsize=11)
    ax.set_ylabel("F1-Score",  fontsize=11)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    plt.xticks(rotation=40, ha="right", fontsize=9)
    plt.tight_layout()

    path = os.path.join(output_dir, "per_class_f1.png")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    b64 = _fig_to_base64(fig)
    plt.close(fig)
    return {"path": path, "base64": b64}


def _plot_training_curves_from_history(
    history: dict,
    output_dir: str
) -> Dict[str, str]:
    """
    Recrée les courbes d'entraînement depuis l'historique JSON.

    Paramètres
    ----------
    history    : dict — Historique chargé depuis training_history.json.
    output_dir : str  — Dossier de sauvegarde des PNG.

    Retourne
    --------
    dict avec les clés 'loss_b64' et 'accuracy_b64' (base64).
    """
    result = {}

    # ── Courbe Loss ──────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history.get("loss",     []), label="Entraînement", color="#1565C0", linewidth=2)
    ax.plot(history.get("val_loss", []), label="Validation",   color="#E53935", linewidth=2, linestyle="--")
    ax.set_title("Courbe de Perte (Loss)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Époque"); ax.set_ylabel("Perte")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "loss_curve.png"), dpi=100, bbox_inches="tight")
    result["loss_b64"] = _fig_to_base64(fig)
    plt.close(fig)

    # ── Courbe Accuracy ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history.get("accuracy",     []), label="Entraînement", color="#1565C0", linewidth=2)
    ax.plot(history.get("val_accuracy", []), label="Validation",   color="#E53935", linewidth=2, linestyle="--")
    ax.set_title("Courbe de Précision (Accuracy)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Époque"); ax.set_ylabel("Précision")
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, "accuracy_curve.png"), dpi=100, bbox_inches="tight")
    result["accuracy_b64"] = _fig_to_base64(fig)
    plt.close(fig)

    return result


# ============================================================
# Fonction principale d'évaluation
# ============================================================

def evaluate_model(
    model_path: Optional[str] = None,
    config:     Optional[dict] = None
) -> Dict[str, Any]:
    """
    Évalue le modèle chargé et retourne toutes les métriques + visualisations.

    Paramètres
    ----------
    model_path : str, optionnel
        Chemin vers le fichier de poids (.h5 ou .keras).
        Par défaut : EVAL_CONFIG["model_path"].
    config : dict, optionnel
        Override partiel de EVAL_CONFIG.

    Retourne
    --------
    dict JSON-sérialisable avec les clés suivantes :

    ✅ Si success == True :
        accuracy             (float) — Précision globale sur le jeu de test.
        loss                 (float) — Perte globale.
        per_class_metrics    (dict)  — Precision/Recall/F1/Support par classe.
        macro_avg            (dict)  — Moyenne simple sur toutes les classes.
        weighted_avg         (dict)  — Moyenne pondérée par support.
        confusion_matrix     (list)  — Matrice 2D sérialisable (int).
        confusion_matrix_img (str)   — PNG encodé en base64.
        f1_chart_img         (str)   — PNG encodé en base64.
        history              (dict)  — Historique d'entraînement (si dispo).
        loss_curve_img       (str)   — Courbe Loss base64 (si dispo).
        accuracy_curve_img   (str)   — Courbe Accuracy base64 (si dispo).
        timestamp            (str)   — Horodatage ISO 8601.

    ❌ Si success == False :
        error (str) — Description de l'erreur.
    """
    cfg = {**EVAL_CONFIG, **(config or {})}
    m_path = model_path or cfg["model_path"]

    os.makedirs(cfg["output_dir"], exist_ok=True)

    try:
        # ── Étape 1 : Vérification du fichier modèle ─────────
        if not os.path.exists(m_path):
            return {
                "success": False,
                "error":   f"Fichier modèle introuvable : '{m_path}'. "
                           f"Entraînez d'abord le modèle."
            }

        # ── Étape 2 : Chargement des données de test ─────────
        print("[EVAL] Chargement des données...")
        _, _, x_test, y_test = load_data()
        y_test_flat = y_test.flatten()          # (N,) requis par sklearn
        class_names = get_class_names()

        # ── Étape 3 : Chargement du modèle ───────────────────
        print(f"[EVAL] Chargement du modèle → {m_path}")
        model = CustomCNN()
        model(tf.random.normal((1, 32, 32, 3)))  # Initialisation des poids
        model.load_weights(m_path)
        model.compile(
            optimizer = "adam",
            loss      = "sparse_categorical_crossentropy",
            metrics   = ["accuracy"]
        )

        # ── Étape 4 : Évaluation globale (Keras) ─────────────
        print("[EVAL] Évaluation Keras...")
        loss, accuracy = model.evaluate(
            x_test, y_test_flat,
            batch_size = cfg["batch_size"],
            verbose    = 0
        )
        print(f"[EVAL] Accuracy={accuracy:.4f} | Loss={loss:.4f}")

        # ── Étape 5 : Prédictions (argmax) ───────────────────
        print("[EVAL] Calcul des prédictions...")
        y_pred_probs = model.predict(
            x_test,
            batch_size = cfg["batch_size"],
            verbose    = 0
        )
        y_pred = np.argmax(y_pred_probs, axis=1)

        # ── Étape 6 : Rapport de classification (sklearn) ────
        # output_dict=True retourne un dict structuré au lieu d'un string
        report = classification_report(
            y_test_flat, y_pred,
            target_names = class_names,
            output_dict  = True,
            labels       = list(range(len(class_names)))
        )

        # Nettoyage : renommage des clés numériques en noms de classes
        per_class = {
            name: {
                "precision": round(report[name]["precision"], 4),
                "recall":    round(report[name]["recall"],    4),
                "f1_score":  round(report[name]["f1-score"],  4),
                "support":   int(report[name]["support"])
            }
            for name in class_names
        }

        # ── Étape 7 : Matrice de confusion + graphiques ──────
        print("[EVAL] Génération des visualisations...")
        cm        = confusion_matrix(y_test_flat, y_pred)
        cm_result = _plot_confusion_matrix(cm, class_names, cfg["output_dir"])
        f1_result = _plot_f1_per_class(report, class_names, cfg["output_dir"])

        # ── Étape 8 : Historique d'entraînement (si dispo) ───
        history          = None
        loss_curve_img   = None
        acc_curve_img    = None
        history_path     = os.path.join(cfg["output_dir"], "training_history.json")
        if os.path.exists(history_path):
            with open(history_path, "r", encoding="utf-8") as fh:
                history = json.load(fh)
            # Régénère les courbes d'entraînement en base64
            curves         = _plot_training_curves_from_history(history, cfg["output_dir"])
            loss_curve_img = curves.get("loss_b64")
            acc_curve_img  = curves.get("accuracy_b64")
            print(f"[EVAL] Historique chargé depuis {history_path}")

        print("[EVAL] ✔ Évaluation terminée.")

        return {
            "success":              True,
            "accuracy":             round(float(accuracy), 4),
            "loss":                 round(float(loss),     4),
            "per_class_metrics":    per_class,
            "macro_avg": {
                "precision": round(report["macro avg"]["precision"], 4),
                "recall":    round(report["macro avg"]["recall"],    4),
                "f1_score":  round(report["macro avg"]["f1-score"],  4),
            },
            "weighted_avg": {
                "precision": round(report["weighted avg"]["precision"], 4),
                "recall":    round(report["weighted avg"]["recall"],    4),
                "f1_score":  round(report["weighted avg"]["f1-score"],  4),
            },
            "confusion_matrix":     cm.tolist(),
            "confusion_matrix_img": cm_result["base64"],
            "f1_chart_img":         f1_result["base64"],
            "history":              history,
            "loss_curve_img":       loss_curve_img,
            "accuracy_curve_img":   acc_curve_img,
            "timestamp":            datetime.now().isoformat(),
        }

    except Exception as exc:
        import traceback
        tb = traceback.format_exc()
        print(f"[EVAL] ERREUR :\n{tb}")
        return {"success": False, "error": str(exc)}


# ============================================================
# Point d'entrée — Exécution directe (python evaluate.py)
# ============================================================
if __name__ == "__main__":
    results = evaluate_model()
    if results["success"]:
        print("\n" + "=" * 55)
        print("  ✅  ÉVALUATION RÉUSSIE")
        print("=" * 55)
        print(f"  Précision globale  : {results['accuracy']:.4f}")
        print(f"  Perte globale      : {results['loss']:.4f}")
        print(f"  F1 macro           : {results['macro_avg']['f1_score']:.4f}")
        print(f"  F1 pondéré         : {results['weighted_avg']['f1_score']:.4f}")
        print()
        print("  Métriques par classe :")
        for cls, m in results["per_class_metrics"].items():
            print(f"    {cls:12s} → P={m['precision']:.3f} "
                  f"R={m['recall']:.3f} F1={m['f1_score']:.3f} "
                  f"(n={m['support']})")
    else:
        print(f"\n  ❌  ERREUR : {results['error']}")
