
import streamlit as st
import joblib
import string
import nltk
import os

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download required NLTK resources if needed
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

# Load trained model and TF-IDF vectorizer
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model = joblib.load(
    os.path.join(BASE_DIR, "models", "spam_model.pkl")
)

tfidf = joblib.load(
    os.path.join(BASE_DIR, "models", "tfidf_vectorizer.pkl")
)

# NLP tools
stop_words = set(stopwords.words("english"))
ps = PorterStemmer()

# Text preprocessing function
def preprocess_email(text):

    if not isinstance(text, str):
        text = ""

    text = text.lower()

    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    tokens = word_tokenize(text)

    words = [
        word for word in tokens
        if word not in stop_words
    ]

    stemmed_words = [
        ps.stem(word) for word in words
    ]

    return " ".join(stemmed_words)


# Streamlit interface
st.title("📧 Spam Email Detector")

st.write(
    "Enter an email below to check whether "
    "it is Spam or Ham."
)

email = st.text_area(
    "Paste your email here:",
    height=200,
    placeholder="Enter your email message..."
)

if st.button("Check Email"):

    if email.strip() == "":
        st.warning("Please enter an email first.")

    else:
        cleaned_email = preprocess_email(email)

        email_vector = tfidf.transform(
            [cleaned_email]
        )

        prediction = model.predict(email_vector)

        if prediction[0] == 1:
            st.error("Spam Email Detected!")

        else:
            st.success("Legitimate Email (Ham)")
