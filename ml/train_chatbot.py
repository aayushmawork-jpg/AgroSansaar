"""Train the AgroSansar chatbot to match questions to intents."""
import json
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

with open("ml/intents.json", encoding="utf-8") as f:
    data = json.load(f)

X, y = [], []
for intent in data["intents"]:
    for pattern in intent["patterns"]:
        X.append(pattern.lower())
        y.append(intent["tag"])

print(f"Loaded {len(X)} example questions across {len(set(y))} intents.")

# 'char_wb' matches chunks of letters, so spelling variants (fertilizer / fertiliser) still connect
model = Pipeline([
    ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))),
    ("clf", LogisticRegression(max_iter=1000)),
])
model.fit(X, y)

joblib.dump(model, "models/chatbot_model.joblib")
print("Done! Saved smarter models/chatbot_model.joblib")