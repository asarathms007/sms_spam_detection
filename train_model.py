# train_model.py
# Downloads the SMS Spam Collection dataset, preprocesses text, trains a TF-IDF + LogisticRegression model,
# and saves model and vectorizer to disk.
import os
import requests
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import re
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords', quiet=True)

DATA_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
os.makedirs("data", exist_ok=True)

def download_dataset(url=DATA_URL, path="data/sms.tsv"):
    if not os.path.exists(path):
        print("Downloading dataset...")
        r = requests.get(url)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
        print("Downloaded to", path)
    else:
        print("Dataset already exists at", path)

def load_dataset(path="data/sms.tsv"):
    df = pd.read_csv(path, sep='\t', header=None, names=['label','message'])
    return df

def preprocess_text(s):
    s = str(s)
    s = s.lower()
    s = re.sub(r'http\S+|www\S+', ' url ', s)
    s = re.sub(r'[^a-z0-9\s]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def main():
    download_dataset()
    df = load_dataset()
    df['message_clean'] = df['message'].apply(preprocess_text)
    X = df['message_clean']
    y = df['label'].map({'ham':0, 'spam':1})

    # feature extraction
    vect = TfidfVectorizer(ngram_range=(1,2), max_df=0.9, min_df=2)
    Xv = vect.fit_transform(X)

    # split
    X_train, X_test, y_train, y_test = train_test_split(Xv, y, test_size=0.2, random_state=42, stratify=y)

    # model training
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    # evaluation
    preds = model.predict(X_test)
    print("Classification report:\n", classification_report(y_test, preds))
    print("Confusion matrix:\n", confusion_matrix(y_test, preds))

    # save
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/model.joblib")
    joblib.dump(vect, "models/vectorizer.joblib")
    print("Saved model and vectorizer to models/")

if __name__ == '__main__':
    main()
