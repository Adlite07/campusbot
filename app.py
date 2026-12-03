import json
import random
import joblib
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

model = joblib.load("model.pkl")
with open("intents.json", encoding="utf-8") as f:
    RESPONSES = {i["tag"]: i["responses"] for i in json.load(f)["intents"]}

THRESHOLD = 0.30
FALLBACK = "Sorry, I didn't understand that. Try asking about courses, admission, fees, timings, hostel or contact."


def get_reply(text):
    probs = model.predict_proba([text.lower()])[0]
    best = probs.argmax()
    confidence = float(probs[best])
    tag = model.classes_[best]
    if confidence < THRESHOLD:
        return FALLBACK, "unknown", confidence
    return random.choice(RESPONSES[tag]), tag, confidence


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify(status="ok")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()
    if not message:
        return jsonify(error="Please send a non-empty 'message'."), 400
    reply, intent, confidence = get_reply(message)
    return jsonify(reply=reply, intent=intent, confidence=round(confidence, 3))


if __name__ == "__main__":
    app.run(debug=True)