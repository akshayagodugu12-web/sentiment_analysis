
# Amazon Product Review Sentiment Analysis

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

# 1. Load dataset
df = pd.read_csv("reviews.csv")

print(df.head())

# 2. Clean data
df = df.dropna()

# 3. Convert text into numbers
vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(df["review"])
y = df["sentiment"]

# 4. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# 5. Train model
model = LogisticRegression()

model.fit(X_train, y_train)

# 6. Predict results
y_pred = model.predict(X_test)

# 7. Check accuracy and F1-score
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred, pos_label="positive"))

# 8. Test a new review
new_review = ["This product is very good"]

new_data = vectorizer.transform(new_review)

prediction = model.predict(new_data)

print("Review Sentiment:", prediction[0])
