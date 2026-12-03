import json
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

with open("intents.json", encoding="utf-8") as f:
    data = json.load(f)

X, y = [], []
for intent in data["intents"]:
    for pattern in intent["patterns"]:
        X.append(pattern.lower())
        y.append(intent["tag"])

model = Pipeline([
    ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))),
    ("clf", LogisticRegression(C=20, max_iter=2000)),
])
model.fit(X, y)

joblib.dump(model, "model.pkl")
print(f"Trained on {len(X)} patterns across {len(set(y))} intents. Saved model.pkl")