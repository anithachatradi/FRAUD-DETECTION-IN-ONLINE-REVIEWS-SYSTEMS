import pandas as pd
import re

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text

def load_data(path):
    df = pd.read_csv(path)
    df["review_text"] = df["review_text"].apply(clean_text)
    return df

if __name__ == "__main__":
    data = load_data("../data/reviews.csv")
    print(data.head())