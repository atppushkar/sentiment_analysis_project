# 🎬 Sentiment Analysis on Reviews using Naive Bayes

A beginner-friendly **Natural Language Processing (NLP) and Machine Learning classification project** that analyzes movie reviews and predicts whether the sentiment is **Positive** or **Negative**.

The project uses the **IMDB Movie Reviews Dataset**, applies text preprocessing and **TF-IDF vectorization**, and trains a **Multinomial Naive Bayes** classifier. A Streamlit application is included for real-time sentiment prediction.

## 📌 Project Overview

- **Problem Type:** Binary Classification
- **Dataset:** IMDB Movie Reviews Dataset
- **Target Variable:** `sentiment`
- **Model:** `MultinomialNB`
- **Text Representation:** TF-IDF
- **Deployment:** Streamlit
- **Model Serialization:** Joblib

The model predicts:

```text
1 → Positive Review
0 → Negative Review
```

The project objective is to classify customer/movie/product reviews as Positive or Negative.

## 📊 Dataset

The project uses the **IMDB Movie Reviews Dataset**.

```text
IMDB_Dataset.csv
```

Kaggle source provided in the project documentation:

https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

Main fields:

```text
review
sentiment
```

Sentiment encoding:

```text
positive → 1
negative → 0
```

## 🧠 Machine Learning Workflow

```text
IMDB Reviews Dataset
        ↓
Load Dataset
        ↓
Check Dataset / Missing Values
        ↓
Clean Review Text
        ↓
Lowercase Text
        ↓
Remove Punctuation
        ↓
Remove Stopwords
        ↓
TF-IDF Vectorization
        ↓
Train/Test Split
        ↓
Multinomial Naive Bayes
        ↓
Prediction
        ↓
Model Evaluation
        ↓
Save Model + Vectorizer
        ↓
Streamlit Application
```

## 🧹 Text Preprocessing

The project cleans review text before model training.

### Lowercase

```python
text = text.lower()
```

### Remove Punctuation

```python
text = text.translate(
    str.maketrans("", "", string.punctuation)
)
```

### Sentiment Encoding

```python
data["sentiment"] = data["sentiment"].map({
    "positive": 1,
    "negative": 0
})
```

The documented workflow includes stopword removal. The provided `clean_text()` implementation explicitly performs lowercase conversion and punctuation removal.

## 🔢 TF-IDF Vectorization

The project converts review text into numerical features using **TF-IDF (Term Frequency–Inverse Document Frequency)**.

```python
TfidfVectorizer(
    stop_words="english",
    max_features=5000
)
```

The vectorizer is fitted on training reviews and then used to transform testing reviews.

## ✂️ Train/Test Split

```python
train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

```text
80% → Training
20% → Testing
```

## 🤖 Machine Learning Model

### Multinomial Naive Bayes

```python
from sklearn.naive_bayes import MultinomialNB

model = MultinomialNB()
```

Training:

```python
model.fit(X_train_tfidf, y_train)
```

Prediction:

```python
y_pred = model.predict(X_test_tfidf)
```

Naive Bayes is used because it is simple, fast, and effective for NLP text-classification tasks.

## 📏 Model Evaluation

The project evaluates the classifier using:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- Classification Report

The documentation does not provide a fixed final accuracy value, so this README intentionally does not claim a specific accuracy.

## 📁 Project Structure

```text
sentiment_analysis_project/
│
├── IMDB_Dataset.csv
├── train_model.py
├── app.py
├── requirements.txt
├── sentiment_model.pkl
└── tfidf_vectorizer.pkl
```

| File | Purpose |
|---|---|
| `IMDB_Dataset.csv` | IMDB movie reviews dataset |
| `train_model.py` | Preprocessing, TF-IDF, training, evaluation, and model saving |
| `app.py` | Streamlit web application |
| `requirements.txt` | Python dependencies |
| `sentiment_model.pkl` | Saved Naive Bayes model |
| `tfidf_vectorizer.pkl` | Saved TF-IDF vectorizer |

## 📦 Installation

Clone the repository:

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd sentiment_analysis_project
```

Install dependencies:

```bash
pip install pandas numpy scikit-learn streamlit joblib
```

### requirements.txt

```text
pandas
numpy
scikit-learn
streamlit
joblib
```

## 🧠 Train the Model

Run:

```bash
python train_model.py
```

The training script:

1. Loads `IMDB_Dataset.csv`
2. Checks the dataset and missing values
3. Cleans review text
4. Encodes sentiment labels
5. Splits the data
6. Creates TF-IDF features
7. Trains Multinomial Naive Bayes
8. Predicts test data
9. Evaluates performance
10. Saves the model and vectorizer

## 💾 Saved Model Files

Training creates:

```text
sentiment_model.pkl
tfidf_vectorizer.pkl
```

using Joblib:

```python
joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "tfidf_vectorizer.pkl")
```

## 🌐 Run the Streamlit App

After training:

```bash
streamlit run app.py
```

The app loads the saved model and vectorizer, accepts a review, converts it to TF-IDF features, and predicts its sentiment.

### App Flow

```text
User enters review
        ↓
Clean review
        ↓
TF-IDF transformation
        ↓
Model prediction
        ↓
Positive / Negative result
```

Possible results:

```text
Positive Review
```

or:

```text
Negative Review
```

If no review is entered, the application asks the user to enter one.

## 💡 Example

### Input

```text
This movie was excellent and very emotional.
```

### Output

```text
Positive Review
```

## 🚀 Future Improvements

- Add stemming or lemmatization
- Improve text preprocessing
- Compare Naive Bayes with Logistic Regression
- Tune TF-IDF parameters
- Add cross-validation
- Add confusion-matrix visualization
- Add word-frequency visualizations
- Improve Streamlit UI
- Deploy the application online
- Expand to additional sentiment classes

## 👨‍💻 Learning Outcomes

This project demonstrates:

- Natural Language Processing
- Text preprocessing
- Sentiment classification
- TF-IDF vectorization
- Train/test splitting
- Multinomial Naive Bayes
- Classification metrics
- Confusion matrix
- Classification report
- Model serialization using Joblib
- Streamlit deployment
- End-to-end NLP machine learning workflow

## ⚠️ Important Note

This is an educational sentiment-analysis project. Predictions depend on the training dataset and model configuration and should not be treated as human-level understanding of language or emotion.

## 📚 Project Reference

This README is based on the provided **Project-3: Sentiment Analysis on Reviews using Naive Bayes** documentation, including its dataset, preprocessing workflow, TF-IDF configuration, Naive Bayes model, evaluation metrics, project structure, Streamlit application, and example outputs.
