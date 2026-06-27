import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("../data/reviews.csv")

print("Dataset Loaded Successfully")
print(df.head())

# Remove missing values
df["review_text"] = df["review_text"].fillna("")

# Convert label column to numeric
df["label"] = pd.to_numeric(df["label"], errors="coerce")

# Remove rows having invalid labels
df = df.dropna(subset=["label"])

# Convert label to integer
df["label"] = df["label"].astype(int)

print("\nMissing Values:")
print(df.isnull().sum())

# Features and Target
X = df["review_text"]
y = df["label"]

# Text Vectorization
vectorizer = TfidfVectorizer(max_features=1000)
X = vectorizer.fit_transform(X)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Model
model = MultinomialNB()

# Train
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

# Save model
joblib.dump(model, "../models/fraud_model.pkl")
joblib.dump(vectorizer, "../models/vectorizer.pkl")

print("\nModel Saved Successfully")
print("fraud_model.pkl")
print("vectorizer.pkl")