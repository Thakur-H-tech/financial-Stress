import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib

data = {
    "text": [
        "swiggy order", "zomato food", "restaurant bill",
        "amazon purchase", "flipkart order", "myntra shopping",
        "uber ride", "ola cab", "petrol pump",
        "salary credited", "bonus received",
        "electricity bill", "internet bill",
        "rent payment"
    ],
    "category": [
        "Food", "Food", "Food",
        "Shopping", "Shopping", "Shopping",
        "Transport", "Transport", "Transport",
        "Income", "Income",
        "Utilities", "Utilities",
        "Rent"
    ]
}

df = pd.DataFrame(data)

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["text"])

model = LogisticRegression()
model.fit(X, df["category"])

joblib.dump(model, "nlp_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("✅ NLP model ready")