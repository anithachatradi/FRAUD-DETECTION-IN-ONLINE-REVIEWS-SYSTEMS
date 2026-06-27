import joblib

model = joblib.load("../models/fraud_model.pkl")
vectorizer = joblib.load("../models/vectorizer.pkl")

while True:

    review = input("\nEnter Review (type exit to quit): ")

    if review.lower() == "exit":
        print("Program Closed")
        break

    review_vector = vectorizer.transform([review])

    prediction = model.predict(review_vector)

    if prediction[0] == 1:
        print("Fraudulent Review")
    else:
        print("Genuine Review")