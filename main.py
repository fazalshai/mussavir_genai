# app.py
import os
import re
import traceback
import logging
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
from nltk.stem.porter import PorterStemmer
import joblib

# --------------------
# Configuration + logging
# --------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODEL_FILE = "spam_model.pkl"
VECT_FILE = "tfidf_vectorizer.pkl"

ps = PorterStemmer()

# --------------------
# Safe model loading
# --------------------
def safe_load(path, name):
    try:
        obj = joblib.load(path)
        logger.info("Loaded %s from %s", name, os.path.abspath(path))
        return obj
    except Exception as e:
        logger.exception("Failed to load %s from %s", name, path)
        return None

model = safe_load(MODEL_FILE, "model")
tfidf = safe_load(VECT_FILE, "tfidf_vectorizer")

# --------------------
# Flask app
# --------------------
app = Flask(__name__)
CORS(app)  # dev: allow cross-origin requests (safe for local development)

# Embedded HTML UI (single-file convenience). If you later want to split into templates/, do so.
INDEX_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Email Spam Detector</title>

  <!-- Bootstrap + Google Fonts -->
  <link
    href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css"
    rel="stylesheet"
  />
  <link
    href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap"
    rel="stylesheet"
  />

  <style>
    :root {
      --bg-image: url("https://static.vecteezy.com/system/resources/previews/013/630/282/non_2x/interesting-gradient-design-purple-black-free-photo.jpg");
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body.bg {
      font-family: "Poppins", sans-serif;
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 32px;
      color: #fff;
      background:
        linear-gradient(
          135deg,
          rgba(15, 12, 41, 0.85),
          rgba(48, 43, 99, 0.85),
          rgba(36, 36, 62, 0.85)
        ),
        var(--bg-image) center/cover no-repeat fixed;
      background-blend-mode: overlay;
      animation: bgmove 25s ease-in-out infinite alternate;
    }

    @keyframes bgmove {
      from {
        background-position: center top;
      }
      to {
        background-position: center bottom;
      }
    }

    .card {
      width: 100%;
      max-width: 750px;
      background: rgba(255, 255, 255, 0.08);
      border-radius: 20px;
      padding: 32px 28px;
      color: #fff;
      backdrop-filter: blur(14px) brightness(1.2);
      box-shadow: 0 25px 60px rgba(0, 0, 0, 0.5);
      transition: transform 0.3s ease, box-shadow 0.3s ease;
    }

    .card:hover {
      transform: translateY(-6px);
      box-shadow: 0 35px 80px rgba(0, 0, 0, 0.7);
    }

    .app-title {
      text-align: center;
      margin-bottom: 24px;
      font-weight: 700;
      font-size: 2.2rem;
      letter-spacing: 1.5px;
      text-transform: uppercase;
      /* Multicolor animated gradient */
      background: linear-gradient(
        90deg,
        #ff6b6b,
        #feca57,
        #1dd1a1,
        #54a0ff,
        #5f27cd,
        #ff9ff3,
        #ff6b6b
      );
      background-size: 400% 100%;
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      animation: rainbowText 5s ease-in-out infinite;
    }

    @keyframes rainbowText {
      0% {
        background-position: 0% 50%;
      }
      50% {
        background-position: 100% 50%;
      }
      100% {
        background-position: 0% 50%;
      }
    }

    .field-label {
      font-size: 0.9rem;
      margin-bottom: 6px;
      opacity: 0.85;
    }

    textarea {
      width: 100%;
      padding: 16px;
      border-radius: 12px;
      border: none;
      font-size: 1rem;
      min-height: 160px;
      margin-bottom: 18px;
      background: rgba(255, 255, 255, 0.96);
      color: #111;
      resize: vertical;
      transition: box-shadow 0.3s ease, transform 0.2s ease;
    }

    textarea:focus {
      outline: none;
      box-shadow: 0 0 14px rgba(138, 77, 255, 0.7);
      transform: scale(1.02);
    }

    .btn-primary {
      width: 100%;
      padding: 14px;
      border-radius: 50px;
      font-weight: 700;
      border: none;
      color: #fff;
      background: linear-gradient(135deg, #6a5af9, #7f54ff, #b14cff);
      box-shadow: 0 8px 25px rgba(177, 76, 255, 0.4);
      transition: background 0.4s ease, transform 0.2s ease, box-shadow 0.3s ease;
    }

    .btn-primary:hover:not(:disabled) {
      background: linear-gradient(135deg, #b14cff, #7f54ff, #6a5af9);
      transform: scale(1.03);
      box-shadow: 0 10px 30px rgba(177, 76, 255, 0.55);
    }

    .btn-primary:disabled {
      opacity: 0.7;
      cursor: not-allowed;
    }

    .result {
      margin-top: 20px;
      padding: 20px;
      border-radius: 12px;
      text-align: center;
      font-weight: 500;
      transition: transform 0.2s ease, box-shadow 0.2s ease;
    }

    .result.spam {
      background: rgba(255, 76, 76, 0.12);
      border: 1px solid #ff4c4c;
      color: #ffdddd;
      box-shadow: 0 0 18px rgba(255, 76, 76, 0.25);
    }

    .result.ok {
      background: rgba(76, 175, 80, 0.12);
      border: 1px solid #00ff88;
      color: #e8fff0;
      box-shadow: 0 0 18px rgba(0, 255, 136, 0.25);
    }

    .result-title {
      margin: 0;
      font-size: 1.3rem;
      font-weight: 700;
    }

    .result-text {
      margin-top: 10px;
      font-size: 0.95rem;
    }

    .result-input {
      margin-top: 8px;
      font-size: 0.85rem;
      opacity: 0.9;
    }

    .loading {
      text-align: center;
      font-weight: 700;
      margin-top: 12px;
      color: #fff;
      letter-spacing: 1px;
      animation: pulse 1.5s infinite;
    }

    @keyframes pulse {
      0%,
      100% {
        opacity: 0.7;
      }
      50% {
        opacity: 1;
      }
    }
  </style>
</head>

<body class="bg">
  <div class="card">
    <h1 class="app-title">Email Spam Detector</h1>

    <label for="message" class="field-label">Paste your email content:</label>
    <textarea
      id="message"
      placeholder="📧 Check your email here..."
    ></textarea>

    <button id="checkBtn" class="btn btn-primary">
      Check Message
    </button>

    <div id="result"></div>
  </div>

  <script>
    const messageEl = document.getElementById("message");
    const btn = document.getElementById("checkBtn");
    const resultDiv = document.getElementById("result");

    function renderResult({ type, title, text, input }) {
      const isSpam = type === "spam";
      const truncatedInput =
        input && input.length > 300 ? input.slice(0, 300) + "..." : input || "";

      resultDiv.innerHTML = `
        <div class="result ${isSpam ? "spam" : "ok"}">
          <h2 class="result-title">${title}</h2>
          ${
            text
              ? `<p class="result-text">${text}</p>`
              : ""
          }
          ${
            truncatedInput
              ? `<p class="result-input">Input: <strong>${truncatedInput}</strong></p>`
              : ""
          }
        </div>
      `;
    }

    async function checkSpam() {
      const message = messageEl.value.trim();

      if (!message) {
        alert("Please enter a message");
        return;
      }

      btn.disabled = true;
      btn.textContent = "Analyzing...";
      resultDiv.innerHTML = '<div class="loading">🔍 Analyzing message...</div>';

      try {
        const response = await fetch("/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message }),
        });

        const contentType = response.headers.get("content-type") || "";
        let data = null;

        if (contentType.includes("application/json")) {
          data = await response.json();
        } else {
          const text = await response.text();
          throw new Error(
            "Server did not return JSON. Response: " + (text || "[empty]")
          );
        }

        if (response.ok) {
          const label = (data.label || "").toString();
          const isSpam =
            label.toLowerCase() === "spam" || String(data.prediction) === "1";

          renderResult({
            type: isSpam ? "spam" : "ok",
            title: isSpam ? "🚫 SPAM DETECTED" : "✅ LEGITIMATE MESSAGE",
            text: `Prediction: <strong>${label.toUpperCase()}</strong>`,
            input: data.input,
          });
        } else {
          renderResult({
            type: "spam",
            title: "❌ Error",
            text: data && data.error ? data.error : "Server returned an error.",
            input: "",
          });
        }
      } catch (error) {
        renderResult({
          type: "spam",
          title: "⚠️ Error",
          text: error.message,
          input: "",
        });
      } finally {
        btn.disabled = false;
        btn.textContent = "Check Message";
      }
    }

    // Button click
    btn.addEventListener("click", checkSpam);

    // Ctrl+Enter shortcut
    messageEl.addEventListener("keydown", (e) => {
      if (e.ctrlKey && e.key === "Enter") {
        checkSpam();
      }
    });
  </script>
</body>
</html>
"""

# --------------------
# Utilities
# --------------------
def preprocess_text(text: str) -> str:
    # keep alphanumeric, lowercase, porter stem
    text = re.sub('[^a-zA-Z0-9]', ' ', str(text))
    text = text.lower()
    words = text.split()
    words = [ps.stem(w) for w in words]
    return ' '.join(words)

# --------------------
# Routes
# --------------------
@app.route("/", methods=["GET"])
def home():
    # Serve the UI
    return render_template_string(INDEX_HTML)

@app.route("/predict", methods=["POST"])
def predict():
    # robust JSON parsing
    try:
        data = request.get_json(force=True, silent=False)
    except Exception as e:
        logger.warning("Failed to parse JSON: %s", e)
        return jsonify({"error": "Invalid JSON body. Send application/json with {'message': '...'}."}), 400

    if not data or "message" not in data:
        return jsonify({"error": "Please send JSON with a 'message' field, e.g. {'message': 'hello world'}."}), 400

    if model is None or tfidf is None:
        logger.error("Model or vectorizer not loaded. MODEL_FILE=%s VECT_FILE=%s", MODEL_FILE, VECT_FILE)
        return jsonify({"error": "Server model not available. Check server logs."}), 500

    try:
        user_msg = data["message"]
        cleaned = preprocess_text(user_msg)
        vectorized = tfidf.transform([cleaned])
        pred = model.predict(vectorized)[0]
        label = "spam" if int(pred) == 1 else "ham"
        return jsonify({"input": user_msg, "prediction": int(pred), "label": label}), 200

    except Exception:
        tb = traceback.format_exc()
        logger.error("Unhandled exception during prediction: %s", tb)
        return jsonify({"error": "Internal server error during prediction. See server logs."}), 500

@app.route("/health", methods=["GET"])
def health():
    ok = model is not None and tfidf is not None
    return jsonify({"status": "ok" if ok else "model_missing", "model_loaded": ok}), 200

# --------------------
# Run
# --------------------
if __name__ == "__main__":
    # Ensure working directory is the script's directory to find the .pkl files
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    logger.info("Starting Flask server on http://127.0.0.1:5000/")
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)