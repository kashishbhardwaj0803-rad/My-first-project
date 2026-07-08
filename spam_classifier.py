import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

data = {
    'text': [
        "Get rich quick! Click here to win a free iPhone now!",
        "Hey, are we still meeting for lunch today at 1 PM?",
        "URGENT: Your account has been compromised. Verify immediately.",
        "Please review the attached project report and share your feedback.",
        "CONGRATULATIONS! You have won a cash prize of $10,000.",
        "Don't forget to buy milk on your way back home."
    ],
    'label': ['spam', 'ham', 'spam', 'ham', 'spam', 'ham']
}
df = pd.DataFrame(data)

X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.3, random_state=42)

vectorizer = TfidfVectorizer(stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_tfidf, y_train)

predictions = model.predict(X_test_tfidf)
print("Model Accuracy:", accuracy_score(y_test, predictions))

def predict_email(new_email):
    email_tfidf = vectorizer.transform([new_email])
    result = model.predict(email_tfidf)
    return result

sample_text = "Win a free holiday trip now, click this link!"
print(f"Classification Result: {predict_email(sample_text)}")
