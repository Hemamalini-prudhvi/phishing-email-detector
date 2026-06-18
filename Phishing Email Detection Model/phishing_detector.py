import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix

# Sample dataset (you can expand later)
data = {
    "email": [
        "Click here to win money",
        "Your account has been hacked",
        "Hello friend how are you",
        "Meeting scheduled tomorrow",
        "Win a free iPhone now",
        "Important update your bank details",
        "Project discussion at 5pm",
        "Lunch plan today"
    ],
    "label": [
        "phishing",
        "phishing",
        "safe",
        "safe",
        "phishing",
        "phishing",
        "safe",
        "safe"
    ]
}

df = pd.DataFrame(data)

# Convert text to numbers
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(df["email"])
y = df["label"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

# Confusion Matrix
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Test with user input
user_input = input("Enter email text: ")
input_data = vectorizer.transform([user_input])
prediction = model.predict(input_data)

print("Prediction:", prediction[0])