import os
import re
import traceback
import logging

from flask import Flask, request, jsonify
from nltk.stem.porter import PorterStemmer
import joblib

# ---------------- Configuration / Logging ----------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s"
)
logger = logging.getLogger(__name__)

# Handle __file__ safely (e.g., some environments may not define it)
try:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    BASE_DIR = os.getcwd()

MODEL_FILE = os.path.join(BASE_DIR, "spam_model.pkl")
VECT_FILE = os.path.join(BASE_DIR, "tfidf_vectorizer.pkl")

ps = PorterStemmer()

# ---------------- Load model & vectorizer (safe) ----------------
model = None
tfidf = None


def safe_load(path: str, name: str):
    if not os.path.exists(path):
        logger.error("%s file not found at %s", name, path)
        return None

    try:
        obj = joblib.load(path)
        logger.info("Loaded %s from %s", name, path)
        return obj
    except Exception:
        logger.exception("Failed to load %s from %s", name, path)
        return None


model = safe_load(MODEL_FILE, "model")
tfidf = safe_load(VECT_FILE, "tfidf_vectorizer")

# ---------------- Flask app ----------------
app = Flask(__name__)


def preprocess_text(text: str) -> str:
    """
    Basic preprocessing:
    - Keep only alphanumeric characters
    - Lowercase
    - Tokenize and stem
    """
    text = re.sub(r"[^a-zA-Z0-9]", " ", str(text))
    text = text.lower()
    words = text.split()
    words = [ps.stem(w) for w in words]
    return " ".join(words)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "status": "ok",
        "message": "Spam Detection API is running ✅"
    }), 200


@app.route("/predict", methods=["POST"])
def predict():
    """
    Expects JSON: {"message": "your text here"}
    Returns JSON: {"input": "...", "prediction": 0/1, "label": "ham"/"spam"}
    """
    try:
        # Use silent=True so bad/empty JSON doesn't immediately raise an exception
        data = request.get_json(force=False, silent=True)

        if not data or "message" not in data:
            return jsonify({
                "error": "Please send JSON with a 'message' field, e.g. {'message': 'hello world'}."
            }), 400

        if model is None or tfidf is None:
            logger.error("Model or TF-IDF vectorizer not loaded at startup.")
            return jsonify({
                "error": "Server model not available. Check server logs / model files."
            }), 500

        user_msg = data["message"]
        cleaned = preprocess_text(user_msg)

        # Vectorize
        try:
            vectorized = tfidf.transform([cleaned])
        except Exception as e:
            logger.exception("TF-IDF transform failed")
            return jsonify({"error": f"Vectorization failed: {e}"}), 500

        # Predict
        try:
            pred = model.predict(vectorized)[0]
        except Exception as e:
            logger.exception("Model prediction failed")
            return jsonify({"error": f"Model prediction failed: {e}"}), 500

        label = "spam" if int(pred) == 1 else "ham"

        return jsonify({
            "input": user_msg,
            "prediction": int(pred),
            "label": label
        }), 200

    except Exception:
        # catch-all so the response is always JSON
        tb = traceback.format_exc()
        logger.error("Unhandled exception in /predict: %s", tb)
        return jsonify({
            "error": "Internal server error. See server logs for details."
        }), 500


if __name__ == "__main__":
    # Only for development. In production, use gunicorn/uwsgi + reverse proxy.
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)

