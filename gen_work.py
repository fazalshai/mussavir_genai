# ================================
# Use Saved Spam Model
# (Loads pickle files and checks messages)
# ================================

import re
from nltk.stem.porter import PorterStemmer
import joblib

ps = PorterStemmer()

# --- load saved model & vectorizer ---
model = joblib.load("spam_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

# --- same preprocessing as training ---
def preprocess_text(text):
    text = re.sub('[^a-zA-Z0-9]', ' ', str(text))
    text = text.lower()
    words = text.split()
    words = [ps.stem(w) for w in words]
    return ' '.join(words)

def check_spam(message: str) -> str:
    """
    Uses the saved model to predict spam/ham.
    (No retraining required)
    """
    cleaned = preprocess_text(message)
    vectorized = tfidf.transform([cleaned]).toarray()
    pred = model.predict(vectorized)[0]   # 1 = spam, 0 = ham
    return "🚨 SPAM" if pred == 1 else "✅ NOT SPAM"

# --- simple interactive loop ---
if __name__ == "__main__":
    print("\n==============================")
    print("🔹 Enter a message to check if it's SPAM or NOT SPAM.")
    print("🔹 Type 'exit' to quit.\n")

    while True:
        user_msg = input("Enter a message: ")
        if user_msg.strip().lower() == "exit":
            print("Exiting spam checker. Bye SIR 👋")
            break
        print(f"Prediction: {check_spam(user_msg)}\n")
