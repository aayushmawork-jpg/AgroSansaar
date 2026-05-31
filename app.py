"""AgroSansar - AI-powered bilingual farming assistant (with history database)."""
import json
import sqlite3
from datetime import datetime
import numpy as np
import joblib
from PIL import Image
from flask import Flask, render_template, request, jsonify
from deep_translator import GoogleTranslator
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from google import genai
from google.genai import types
from config import GEMINI_API_KEY

app = Flask(__name__)

# ---------- Database (SQLite) ----------
def init_db():
    conn = sqlite3.connect("database.db")
    conn.execute("""CREATE TABLE IF NOT EXISTS chat_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        question TEXT, answer TEXT, lang TEXT, created_at TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS detection_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        disease TEXT, confidence REAL, created_at TEXT)""")
    conn.commit()
    conn.close()

def save_chat(question, answer, lang):
    conn = sqlite3.connect("database.db")
    conn.execute("INSERT INTO chat_history (question, answer, lang, created_at) VALUES (?, ?, ?, ?)",
                 (question, answer, lang, datetime.now().strftime("%Y-%m-%d %H:%M")))
    conn.commit()
    conn.close()

def save_detection(disease, confidence):
    conn = sqlite3.connect("database.db")
    conn.execute("INSERT INTO detection_history (disease, confidence, created_at) VALUES (?, ?, ?)",
                 (disease, confidence, datetime.now().strftime("%Y-%m-%d %H:%M")))
    conn.commit()
    conn.close()

init_db()  # creates database.db automatically the first time

# ---------- Tomato disease model ----------
model = load_model("models/tomato_model.keras")
with open("models/class_names.json") as f:
    class_names = json.load(f)

DISEASE_INFO = {
    "Tomato___Bacterial_spot": ("Bacterial Spot", "Remove affected leaves, avoid overhead watering, use a copper-based spray."),
    "Tomato___Early_blight": ("Early Blight", "Remove lower infected leaves, rotate crops, apply a suitable fungicide."),
    "Tomato___Late_blight": ("Late Blight", "Remove and destroy infected plants quickly, apply fungicide, keep leaves dry."),
    "Tomato___Leaf_Mold": ("Leaf Mold", "Improve airflow, reduce humidity, avoid wetting the leaves."),
    "Tomato___Septoria_leaf_spot": ("Septoria Leaf Spot", "Remove infected leaves, mulch the soil, apply fungicide."),
    "Tomato___Spider_mites Two-spotted_spider_mite": ("Spider Mites", "Spray water under the leaves, use insecticidal soap or neem oil."),
    "Tomato___Target_Spot": ("Target Spot", "Remove affected leaves, improve airflow, apply fungicide if severe."),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": ("Yellow Leaf Curl Virus", "Control whiteflies, remove infected plants, use resistant varieties."),
    "Tomato___Tomato_mosaic_virus": ("Mosaic Virus", "Remove infected plants, wash hands and tools, use resistant seeds."),
    "Tomato___healthy": ("Healthy", "Your tomato leaf looks healthy. Keep up the good care!"),
}

# ---------- Chatbot: intent classifier ----------
chatbot_model = joblib.load("models/chatbot_model.joblib")
with open("ml/intents.json", encoding="utf-8") as f:
    intents_data = json.load(f)
responses = {i["tag"]: i["response"] for i in intents_data["intents"]}

# ---------- Chatbot: Gemini fallback ----------
gemini_client = genai.Client(api_key=GEMINI_API_KEY)

def ask_gemini(history, lang):
    language = "Nepali, written ONLY in clean, correct Devanagari script (for example: नमस्कार). Never mix English letters or word-fragments inside a Nepali word, and never use romanized Latin Nepali" if lang == "ne" else "English"
    system = (
        "You are AgroSansar, a warm and friendly farming assistant for farmers in Nepal. "
        "Chat naturally and match the user's energy: if they are casual or playful, keep it casual and short; "
        "if they ask a real question, be helpful and clear. Do NOT repeat your introduction or list your "
        "features in every reply - only say what you can do if the user actually asks. Vary your wording so "
        "you never sound repetitive or robotic. You know farming, crops, soil, and weather well, but you can "
        "chat about anything. If the user is rude, stay relaxed, kind, and good-humoured. "
        f"Always reply in {language}. Keep replies short - usually 1 to 2 sentences for small talk."
    )
    contents = []
    for turn in history[-10:]:
        role = "user" if turn.get("role") == "user" else "model"
        contents.append({"role": role, "parts": [{"text": turn.get("text", "")}]})
    try:
        resp = gemini_client.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=contents,
            config=types.GenerateContentConfig(system_instruction=system),
        )
        return resp.text.strip()
    except Exception:
        return "Sorry, I had a little trouble answering just now. Please try again in a moment."

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/detect", methods=["GET", "POST"])
def detect():
    result = None
    error = None
    if request.method == "POST":
        photo = request.files.get("leaf")
        if not photo or photo.filename == "":
            error = "Please choose an image file first."
        else:
            try:
                img = Image.open(photo).convert("RGB").resize((224, 224))
                x = preprocess_input(np.expand_dims(np.array(img, dtype="float32"), axis=0))
                preds = model.predict(x)
                idx = int(np.argmax(preds))
                confidence = round(float(np.max(preds)) * 100, 1)
                nice_name, advice = DISEASE_INFO.get(class_names[idx], (class_names[idx], ""))
                result = {"name": nice_name, "advice": advice, "confidence": confidence}
                save_detection(nice_name, confidence)
            except Exception:
                error = "Sorry, that file could not be read. Please upload an image (JPG, PNG, or WEBP) of a tomato leaf."
    return render_template("detect.html", result=result, error=error)

@app.route("/chat", methods=["GET", "POST"])
def chat():
    if request.method == "GET":
        return render_template("chat.html")

    data = request.get_json()
    history = data.get("history", [])
    lang = data.get("lang", "en")
    if not history:
        return jsonify({"response": "Please type a question."})

    message = history[-1].get("text", "").strip()
    if not message:
        return jsonify({"response": "Please type a question."})

    english_msg = GoogleTranslator(source="ne", target="en").translate(message) if lang == "ne" else message
    probs = chatbot_model.predict_proba([english_msg])[0]
    best = float(np.max(probs))
    tag = chatbot_model.classes_[int(np.argmax(probs))]

    THRESHOLD = 0.35
    if best >= THRESHOLD:
        english_response = responses.get(tag, "")
        final = GoogleTranslator(source="en", target="ne").translate(english_response) if lang == "ne" else english_response
    else:
        final = ask_gemini(history, lang)

    save_chat(message, final, lang)   # <-- save to database
    return jsonify({"response": final})

@app.route("/history")
def history_page():
    conn = sqlite3.connect("database.db")
    conn.row_factory = sqlite3.Row
    chats = conn.execute("SELECT * FROM chat_history ORDER BY id DESC LIMIT 20").fetchall()
    detections = conn.execute("SELECT * FROM detection_history ORDER BY id DESC LIMIT 20").fetchall()
    conn.close()
    return render_template("history.html", chats=chats, detections=detections)

if __name__ == "__main__":
    app.run(debug=True)