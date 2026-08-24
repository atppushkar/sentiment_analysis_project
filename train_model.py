# Sentiment Analysis on Reviews using Naive Bayes
# Beginner-friendly Python code with comments
# Step 1: Import required libraries

import pandas as pd
import string
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Step 2: Load dataset
# Dataset file should be in the same folder
data = pd.read_csv("IMDB_Dataset.csv")

# Step 3: Display first 5 records
print(data.head())

# Step 4: Check dataset shape
print("Dataset Shape:", data.shape)

# Step 5: Check missing values
print("Missing Values:")
print(data.isnull().sum())

# Step 6: Create text cleaning function
def clean_text(text):
 """
 This function cleans review text.
 It converts text into lowercase and removes punctuation.
 """
 
 # Convert text into lowercase
 text = text.lower()


 # Remove punctuation marks
 text = text.translate(str.maketrans("", "", string.punctuation))
 
 return text

#cheak text

print(text)


# Step 7: Apply text cleaning on review column
data["review"] = data["review"].apply(clean_text)
# Step 8: Convert target column into numeric values
# positive = 1
# negative = 0
data["sentiment"] = data["sentiment"].map({
 "positive": 1,
 "negative": 0
})

# Step 9: Separate input and output
X = data["review"]
y = data["sentiment"]
# Step 10: Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
 X,
 y,
 test_size=0.2,
 random_state=42
)

# Step 11: Convert text into numbers using TF-IDF
# Machine learning models cannot understand text directly
# TF-IDF converts words into numerical values
vectorizer = TfidfVectorizer(
 stop_words="english",
 max_features=5000
)
# Fit TF-IDF on training data
X_train_tfidf = vectorizer.fit_transform(X_train)

# Transform testing data
X_test_tfidf = vectorizer.transform(X_test)

# Step 12: Create Naive Bayes model
model = MultinomialNB()

# Step 13: Train the model
model.fit(X_train_tfidf, y_train)

# Step 14: Predict test data
y_pred = model.predict(X_test_tfidf)

# Step 15: Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("Accuracy:", accuracy)
print("Confusion Matrix:")
print(cm)

print("Classification Report:")
print(report)

# Step 16: Save trained model
joblib.dump(model, "sentiment_model.pkl")

# Step 17: Save TF-IDF vectorizer
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
print("Model and vectorizer saved successfully!")
