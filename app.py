from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("models/fraud_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

@app.route("/", methods=["GET", "POST"])
def home():

    result = ""

    if request.method == "POST":

        review = request.form["review"]

        review_vector = vectorizer.transform([review])

        prediction = model.predict(review_vector)

        if prediction[0] == 1:
            result = "Fraudulent Review"
        else:
            result = "Genuine Review"

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)