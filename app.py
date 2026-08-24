# Streamlit App for Sentiment Analysis using Naive Bayes
# Beginner-friendly code with comments
# Step 1: Import required libraries
import streamlit as st
import joblib
import string
# Step 2: Load saved model and vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")
# Step 3: Create text cleaning function
def clean_text(text):
 """
 This function cleans user input text.
 """
 # Convert text into lowercase
 text = text.lower()
 # Remove punctuation
 text = text.translate(str.maketrans("", "", string.punctuation))
 return text


# Step 4: Streamlit app title
st.title("Sentiment Analysis on Reviews")

# Step 5: App description
st.write("This app predicts whether a review is Positive or Negative.")

# Step 6: Take review input from user
review = st.text_area("Enter your review here")

# Step 7: Predict sentiment when button is clicked
if st.button("Predict Sentiment"):
    
    # Check if user entered text
    
 if review.strip() == "":
     
    st.warning("Please enter a review.")
 
 else:
     
    # Clean the review
    cleaned_review = clean_text(review)
 
    # Convert review text into TF-IDF format
 
    review_vector = vectorizer.transform([cleaned_review])
    # Predict sent
    prediction = model.predict(review_vector)
    
    # Display result
    
 if prediction[0] == 1:
     
    st.success("Positive Review")
    
 else:
     
    st.error("Negative Review")

    

 
