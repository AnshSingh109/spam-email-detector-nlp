
import streamlit as st
import joblib
import string
import nltk
import os

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MailGuard AI",
    page_icon="📧",
    layout="wide"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main-title {
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 0px;
}

.subtitle {
    color: #9CA3AF;
    font-size: 16px;
    margin-top: 5px;
}

.result-card {
    padding: 22px;
    border-radius: 12px;
    margin-top: 15px;
    border: 1px solid rgba(128,128,128,0.25);
}

.spam-card {
    background-color: rgba(220, 38, 38, 0.12);
}

.ham-card {
    background-color: rgba(22, 163, 74, 0.12);
}

.section-title {
    font-size: 23px;
    font-weight: 700;
    margin-top: 20px;
}

div.stButton > button {
    width: 100%;
    border-radius: 9px;
    font-weight: 600;
    min-height: 45px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD NLTK RESOURCES
# ==========================================

@st.cache_resource
def load_nltk_resources():

    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    nltk.download("stopwords", quiet=True)

    stop_words = set(stopwords.words("english"))
    ps = PorterStemmer()

    return stop_words, ps


stop_words, ps = load_nltk_resources()


# ==========================================
# 4. LOAD TRAINED MODEL
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "spam_model.pkl"
)

TFIDF_PATH = os.path.join(
    BASE_DIR, "models", "tfidf_vectorizer.pkl"
)


@st.cache_resource
def load_models():

    model = joblib.load(MODEL_PATH)
    tfidf = joblib.load(TFIDF_PATH)

    return model, tfidf


model, tfidf = load_models()


# ==========================================
# 5. TEXT PREPROCESSING
# ==========================================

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


# ==========================================
# 6. SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []


# ==========================================
# 7. SIDEBAR
# ==========================================

with st.sidebar:

    st.title("📧 MailGuard AI")

    st.caption("Intelligent Email Protection")

    st.divider()

    st.subheader("About Project")

    st.write(
        "An NLP-based machine learning application "
        "that identifies unwanted emails using "
        "TF-IDF and Logistic Regression."
    )

    st.divider()

    st.subheader("Technology Stack")

    st.write("""
    - Python
    - NLTK
    - TF-IDF
    - Logistic Regression
    - Scikit-learn
    - Streamlit
    """)

    st.divider()

    st.subheader("Model Information")

    st.write("**Algorithm:** Logistic Regression")
    st.write("**Features:** 5,000")
    st.write("**Test Accuracy:** 98.89%")

    st.divider()

    st.caption("AI Project #2 | NLP Classification")


# ==========================================
# 8. MAIN HEADER
# ==========================================

st.markdown(
    '<div class="main-title">📧 MailGuard AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Smart Spam Detection powered by Natural Language Processing'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# ==========================================
# 9. EMAIL INPUT
# ==========================================

st.markdown(
    '<div class="section-title">Analyze Your Email</div>',
    unsafe_allow_html=True
)

st.write(
    "Paste an email below to check whether it is Spam or Ham."
)

email = st.text_area(
    "Email Content",
    height=190,
    placeholder="Paste your email message here...",
    label_visibility="collapsed"
)

analyze = st.button(
    "🔍 Analyze Email",
    use_container_width=True
)


# ==========================================
# 10. EMAIL PREDICTION
# ==========================================

if analyze:

    if not email.strip():

        st.warning("Please enter an email before analyzing.")

    else:

        cleaned_email = preprocess_email(email)

        email_vector = tfidf.transform(
            [cleaned_email]
        )

        prediction = model.predict(email_vector)

        probabilities = model.predict_proba(
            email_vector
        )[0]

        classes = list(model.classes_)

        spam_index = classes.index(1)
        ham_index = classes.index(0)

        spam_probability = (
            probabilities[spam_index] * 100
        )

        ham_probability = (
            probabilities[ham_index] * 100
        )

        result = (
            "Spam" if prediction[0] == 1 else "Ham"
        )

        # Display result

        st.divider()

        st.markdown(
            '<div class="section-title">Analysis Result</div>',
            unsafe_allow_html=True
        )

        if result == "Spam":

            st.markdown(
                '<div class="result-card spam-card">'
                '<h2>🚨 Spam Email Detected</h2>'
                '<p>This email has been classified as Spam.</p>'
                '</div>',
                unsafe_allow_html=True
            )

        else:

            st.markdown(
                '<div class="result-card ham-card">'
                '<h2>✅ Legitimate Email (Ham)</h2>'
                '<p>This email has been classified as legitimate.</p>'
                '</div>',
                unsafe_allow_html=True
            )

        # Probability metrics

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Spam Probability",
                f"{spam_probability:.2f}%"
            )

            st.progress(
                spam_probability / 100
            )

        with col2:

            st.metric(
                "Ham Probability",
                f"{ham_probability:.2f}%"
            )

            st.progress(
                ham_probability / 100
            )

        # Save history

        history_record = {

            "Email": email,

            "Prediction": result,

            "Spam Probability": (
                f"{spam_probability:.2f}%"
            ),

            "Ham Probability": (
                f"{ham_probability:.2f}%"
            )
        }

        st.session_state.history.append(
            history_record
        )


# ==========================================
# 11. PREDICTION HISTORY
# ==========================================

st.divider()

st.markdown(
    '<div class="section-title">📋 Email Prediction History</div>',
    unsafe_allow_html=True
)

if st.session_state.history:

    st.metric(
        "Total Emails Checked",
        len(st.session_state.history)
    )

    for index, record in enumerate(
        reversed(st.session_state.history),
        start=1
    ):

        with st.expander(
            f"Email #{len(st.session_state.history) - index + 1} "
            f"— {record['Prediction']}"
        ):

            st.write("**Email Content:**")

            st.write(record["Email"])

            st.write(
                "**Prediction:**",
                record["Prediction"]
            )

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Spam Probability",
                    record["Spam Probability"]
                )

            with col2:

                st.metric(
                    "Ham Probability",
                    record["Ham Probability"]
                )

    if st.button(
        "🗑️ Clear Prediction History",
        use_container_width=True
    ):

        st.session_state.history.clear()

        st.rerun()

else:

    st.info(
        "No prediction history yet. "
        "Analyze your first email to get started!"
    )


# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.caption(
    "MailGuard AI | Built with Python, NLTK, "
    "TF-IDF, Scikit-learn and Streamlit."
)

st.caption(
    "AI Project #2 — Spam Email Detector with NLP"
)
