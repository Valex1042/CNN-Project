"""
API Flask — Déploiement du Modèle CNN CIFAR-10.
===============================================
Ce fichier est le point d'entrée de l'application web.
Il expose une interface REST complète et sert l'interface HTML.

ROUTES DISPONIBLES :
────────────────────────────────────────────────────
  GET  /                      → Interface de déploiement (HTML)
  GET  /api/status            → État du serveur et du modèle
  POST /api/train             → Lancer l'entraînement en arrière-plan
  GET  /api/train/progress    → Suivre la progression (polling)
  GET  /api/evaluate          → Évaluer le modèle chargé
  POST /api/predict           → Prédire la classe d'une image uploadée
  GET  /outputs/<fichier>     → Télécharger les fichiers générés
────────────────────────────────────────────────────

Lancement :
    python app.py

Variables d'environnement (optionnelles) :
    FLASK_PORT   → Port d'écoute (défaut : 5000)
    FLASK_DEBUG  → Mode debug "1" ou "0" (défaut : "1")
"""

import io
import os
import json
import threading
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")   # Backend non-interactif (compatible serveur Linux)

from datetime import datetime
from typing import Any, Dict

from flask import Flask, jsonify, request, render_template, send_from_directory
from PIL import Image

from utils.data_loader import get_class_names
from models.cnn_model import CustomCNN
from train import train_model
from evaluate import evaluate_model


# ============================================================
# Initialisation Flask
# Le dossier 'templates/' est automatiquement détecté par Flask
# ============================================================
app = Flask(__name__, template_folder="templates", static_folder="static")


# ============================================================
# Configuration globale de l'application
# Modifier ici pour adapter les chemins ou les limites
# ============================================================
APP_CONFIG: dict = {
    # Chemin vers le checkpoint du meilleur modèle
    "model_path":          "outputs/best_model.h5",

    # Dossier contenant les fichiers générés (courbes, matrices, etc.)
    "output_dir":          "outputs",

    # Taille maximale d'une image uploadée (5 Mo)
    "max_upload_bytes":    5 * 1024 * 1024,

    # Extensions d'images acceptées pour la prédiction
    "allowed_extensions":  {"png", "jpg", "jpeg", "webp"},
}

# Créer le dossier de sortie si absent
os.makedirs(APP_CONFIG["output_dir"], exist_ok=True)


# ============================================================
# État global de l'entraînement
# Partagé entre le thread principal et le thread d'entraînement.
# Toute lecture/écriture doit être protégée par _training_lock.
# ============================================================
_training_lock  = threading.Lock()

_training_state: Dict[str, Any] = {
    "is_training": False,    # True pendant l'entraînement
    "progress":    [],       # Liste des messages de progression
    "results":     None,     # Dict résultats quand terminé (ou None)
    "started_at":  None,     # Horodatage ISO du démarrage
}


# ============================================================
# ── ROUTES HTML ──────────────────────────────────────────────
# ============================================================

@app.route("/")
def index():
    """
    Sert la page HTML principale (interface de déploiement).
    Le template est situé dans templates/index.html.
    """
    return render_template("index.html")


# ============================================================
# ── ROUTES API — STATUT ──────────────────────────────────────
# ============================================================

@app.route("/api/status", methods=["GET"])
def api_status():
    """
    Retourne l'état courant du serveur et du modèle.

    Réponse JSON :
    ─────────────────────────────────────────────────
    server_time   (str)  : Horodatage serveur ISO 8601.
    model_ready   (bool) : True si best_model.h5 existe.
    model_path    (str)  : Chemin du modèle (si ready).
    is_training   (bool) : True si un entraînement est en cours.
    """
    model_ready = os.path.exists(APP_CONFIG["model_path"])
    with _training_lock:
        is_training = _training_state["is_training"]

    return jsonify({
        "server_time": datetime.now().isoformat(),
        "model_ready": model_ready,
        "model_path":  APP_CONFIG["model_path"] if model_ready else None,
        "is_training": is_training,
    })


# ============================================================
# ── ROUTES API — ENTRAÎNEMENT ────────────────────────────────
# ============================================================

@app.route("/api/train", methods=["POST"])
def api_train():
    """
    Lance l'entraînement du modèle en arrière-plan (thread daemon).
    L'API répond immédiatement ; le client suit la progression via /api/train/progress.

    Corps JSON (optionnel) :
    ─────────────────────────────────────────────────
    epochs      (int) : Nombre max d'époques (défaut 50).
    batch_size  (int) : Taille du batch       (défaut 64).
    patience    (int) : Patience EarlyStopping (défaut 5).

    Réponse JSON (202 Accepted) :
    ─────────────────────────────────────────────────
    message     (str) : Confirmation de démarrage.
    started_at  (str) : Horodatage du lancement.

    Erreurs :
    ─────────────────────────────────────────────────
    409 Conflict : Un entraînement est déjà en cours.
    """
    global _training_state

    with _training_lock:
        # Bloquer si un entraînement est déjà actif
        if _training_state["is_training"]:
            return jsonify({"error": "Un entraînement est déjà en cours."}), 409

        # Lecture des paramètres fournis par le client
        params = request.get_json(silent=True) or {}
        config = {
            "epochs":           int(params.get("epochs",     50)),
            "batch_size":       int(params.get("batch_size", 64)),
            "patience":         int(params.get("patience",    5)),
            "output_dir":       APP_CONFIG["output_dir"],
            "model_checkpoint": "best_model.h5",
            "final_model":      "final_model.keras",
            "history_file":     "training_history.json",
        }

        # Réinitialiser l'état avant de lancer
        _training_state = {
            "is_training": True,
            "progress":    ["Démarrage de l'entraînement..."],
            "results":     None,
            "started_at":  datetime.now().isoformat(),
        }

    def _run_training_thread():
        """
        Thread d'entraînement.
        Les messages de progression sont ajoutés à _training_state["progress"].
        """
        def _progress_cb(msg: str):
            with _training_lock:
                _training_state["progress"].append(msg)

        # Appel au module train.py
        results = train_model(config=config, status_callback=_progress_cb)

        with _training_lock:
            _training_state["is_training"] = False
            _training_state["results"]     = results
            status_msg = (
                "✅ Entraînement terminé avec succès."
                if results.get("success")
                else f"❌ Erreur : {results.get('error', 'Inconnue')}"
            )
            _training_state["progress"].append(status_msg)

    # Lancement du thread en arrière-plan
    thread = threading.Thread(target=_run_training_thread, daemon=True)
    thread.start()

    return jsonify({
        "message":   "Entraînement lancé en arrière-plan.",
        "started_at": _training_state["started_at"],
    }), 202


@app.route("/api/train/progress", methods=["GET"])
def api_train_progress():
    """
    Retourne l'état courant de l'entraînement (polling côté client).

    Le client appelle cet endpoint toutes les N secondes jusqu'à
    ce que is_training == False.

    Réponse JSON :
    ─────────────────────────────────────────────────
    is_training (bool)      : True si en cours.
    progress    (list[str]) : Messages de progression accumulés.
    results     (dict|null) : Résultats complets si terminé.
    started_at  (str|null)  : Horodatage du dernier lancement.
    """
    with _training_lock:
        state = {
            "is_training": _training_state["is_training"],
            "progress":    list(_training_state["progress"]),
            "results":     _training_state["results"],
            "started_at":  _training_state["started_at"],
        }
    return jsonify(state)


# ============================================================
# ── ROUTES API — ÉVALUATION ──────────────────────────────────
# ============================================================

@app.route("/api/evaluate", methods=["GET"])
def api_evaluate():
    """
    Évalue le modèle sauvegardé et retourne les métriques + visualisations.

    Déclenche l'évaluation complète (peut durer quelques minutes
    selon la machine).

    Réponse JSON (200) :
    ─────────────────────────────────────────────────
    Voir evaluate.evaluate_model() pour la description complète.

    Erreurs :
    ─────────────────────────────────────────────────
    404 : Modèle non trouvé (entraîner d'abord).
    500 : Erreur lors de l'évaluation.
    """
    if not os.path.exists(APP_CONFIG["model_path"]):
        return jsonify({
            "error": "Modèle non trouvé. Lancez d'abord un entraînement."
        }), 404

    results = evaluate_model(
        model_path = APP_CONFIG["model_path"],
        config     = {
            "model_path": APP_CONFIG["model_path"],
            "output_dir": APP_CONFIG["output_dir"],
            "batch_size": 64,
        }
    )

    if not results.get("success"):
        return jsonify({"error": results.get("error", "Erreur inconnue.")}), 500

    return jsonify(results)


# ============================================================
# ── ROUTES API — PRÉDICTION ──────────────────────────────────
# ============================================================

@app.route("/api/predict", methods=["POST"])
def api_predict():
    """
    Prédit la classe d'une image uploadée.

    Corps multipart/form-data :
    ─────────────────────────────────────────────────
    image (fichier) : PNG, JPG, JPEG ou WEBP.

    Réponse JSON (200) :
    ─────────────────────────────────────────────────
    predicted_class   (str)   : Nom de la classe prédite.
    confidence        (float) : Probabilité associée (0–1).
    all_probabilities (dict)  : Proba de toutes les classes.
    inference_time_ms (float) : Durée d'inférence en ms.

    Erreurs :
    ─────────────────────────────────────────────────
    400 : Aucun fichier, nom vide, ou extension non supportée.
    404 : Modèle non trouvé.
    413 : Image trop volumineuse (> 5 Mo).
    500 : Erreur pendant la prédiction.
    """
    # ── Validation de la requête ───────────────────────────────
    if "image" not in request.files:
        return jsonify({"error": "Aucun champ 'image' dans la requête."}), 400

    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Nom de fichier vide."}), 400

    ext = file.filename.rsplit(".", 1)[-1].lower()
    if ext not in APP_CONFIG["allowed_extensions"]:
        return jsonify({
            "error": f"Extension non supportée : .{ext}. "
                     f"Acceptés : {sorted(APP_CONFIG['allowed_extensions'])}"
        }), 400

    # ── Vérification du modèle ─────────────────────────────────
    if not os.path.exists(APP_CONFIG["model_path"]):
        return jsonify({
            "error": "Modèle non trouvé. Lancez d'abord un entraînement."
        }), 404

    try:
        # ── Lecture et validation de la taille ────────────────
        img_bytes = file.read()
        if len(img_bytes) > APP_CONFIG["max_upload_bytes"]:
            return jsonify({"error": "Image trop volumineuse (max 5 Mo)."}), 413

        # ── Prétraitement : redimensionnement → 32×32 RGB ─────
        img        = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_32     = img.resize((32, 32), Image.LANCZOS)
        img_array  = np.array(img_32, dtype=np.float32) / 255.0
        img_tensor = np.expand_dims(img_array, axis=0)   # Shape (1, 32, 32, 3)

        # ── Chargement du modèle ──────────────────────────────
        # Note : pour de la production à fort trafic, précharger
        # le modèle au démarrage (voir optimisations possibles).
        model = CustomCNN()
        model(tf.random.normal((1, 32, 32, 3)))
        model.load_weights(APP_CONFIG["model_path"])

        # ── Inférence ─────────────────────────────────────────
        t_start = datetime.now()
        probs   = model.predict(img_tensor, verbose=0)[0]   # (10,)
        t_end   = datetime.now()
        infer_ms = (t_end - t_start).total_seconds() * 1000

        class_names   = get_class_names()
        pred_idx      = int(np.argmax(probs))
        pred_class    = class_names[pred_idx]
        confidence    = float(probs[pred_idx])

        return jsonify({
            "predicted_class":   pred_class,
            "confidence":        round(confidence, 4),
            "all_probabilities": {
                class_names[i]: round(float(p), 4)
                for i, p in enumerate(probs)
            },
            "inference_time_ms": round(infer_ms, 2),
        })

    except Exception as exc:
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Erreur lors de la prédiction : {exc}"}), 500


# ============================================================
# ── ROUTES — FICHIERS STATIQUES GÉNÉRÉS ──────────────────────
# ============================================================

@app.route("/outputs/<path:filename>")
def serve_output(filename):
    """
    Sert les fichiers générés dans le dossier outputs/.
    Utilisé pour afficher les courbes d'entraînement en frontend.
    """
    return send_from_directory(APP_CONFIG["output_dir"], filename)


# ============================================================
# Point d'entrée — python app.py
# ============================================================
if __name__ == "__main__":
    port  = int(os.environ.get("FLASK_PORT",  5000))
    debug = os.environ.get("FLASK_DEBUG", "1") == "1"

    print("=" * 60)
    print("   🚀  Serveur Flask  — CNN CIFAR-10")
    print(f"   📍  http://localhost:{port}")
    print(f"   🔧  Mode debug : {'Activé' if debug else 'Désactivé'}")
    print("=" * 60)
    print("   Routes disponibles :")
    print("   GET  /                    → Interface web")
    print("   GET  /api/status          → État du serveur")
    print("   POST /api/train           → Lancer l'entraînement")
    print("   GET  /api/train/progress  → Suivi en temps réel")
    print("   GET  /api/evaluate        → Évaluer le modèle")
    print("   POST /api/predict         → Prédire une image")
    print("=" * 60)

    app.run(debug=debug, host="0.0.0.0", port=port)
