from model import train_models

# Train models
nb, lr, vectorizer = train_models()

while True:
    text = input("\nEnter a sentence: ")

    # Convert input to numbers
    text_vec = vectorizer.transform([text])

    # Predict
    nb_pred = nb.predict(text_vec)[0]
    lr_pred = lr.predict(text_vec)[0]

    print("Naive Bayes:", "Positive" if nb_pred else "Negative")
    print("Logistic Regression:", "Positive" if lr_pred else "Negative")