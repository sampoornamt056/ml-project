import pandas as pd
from preprocess import clean_text
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

def train_models():

    # Load dataset
    data = pd.read_csv("dataset.csv")

    # Clean text
    data['text'] = data['text'].apply(clean_text)

    # Convert text to numbers
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(data['text'])

    y = data['label']

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    # Create models
    nb = MultinomialNB()
    lr = LogisticRegression()

    # Train models
    nb.fit(X_train, y_train)
    lr.fit(X_train, y_train)

    return nb, lr, vectorizer