# Spam Email Detector using NLP

An end-to-end Machine Learning project that classifies emails as **Spam** or **Ham (Legitimate)** using Natural Language Processing (NLP), TF-IDF Vectorization, and Logistic Regression.

The project includes a Streamlit web application that allows users to enter email text and instantly check whether the email is spam or legitimate.

## Project Objective

The main objective is to build an intelligent email classification system that automatically identifies unwanted or spam emails using machine learning techniques.

## Features

- Email classification into Spam and Ham.
- Text preprocessing using NLTK.
- Lowercase conversion and punctuation removal.
- Tokenization and stopword removal.
- Stemming using Porter Stemmer.
- Text feature extraction using TF-IDF.
- Logistic Regression classification model.
- Model evaluation using standard classification metrics.
- Interactive Streamlit web application.
- Real-time email predictions.
- Compare multiple machine learning algorithms.
- Display spam probability percentages.
- Save email prediction history.
- Improve the Streamlit interface.

## Technologies Used

| Technology          | Purpose                     |
| ------------------- | --------------------------- |
| Python              | Programming language        |
| Pandas              | Dataset handling            |
| NumPy               | Numerical operations        |
| NLTK                | Natural Language Processing |
| Scikit-learn        | Machine Learning            |
| TF-IDF              | Text feature extraction     |
| Logistic Regression | Email classification        |
| Joblib              | Saving trained models       |
| Streamlit           | Web application             |

## Project Structure

```text
spam-detector/
│
├── data/
│   └── enron_spam_data.csv
│
├── notebooks/
│   └── training.ipynb
│
├── models/
│   ├── spam_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Dataset Information

This project uses the Enron Spam Dataset for training and testing the email classification model.

- Total Emails: 33,716
- Spam Emails: 17,171
- Ham Emails: 16,545

**Dataset Distribution:**

| Category |  Count | Percentage |
| -------- | -----: | ---------: |
| Spam     | 17,171 |     50.93% |
| Ham      | 16,545 |     49.07% |

Labels used:

- `0` = Ham (Legitimate Email)
- `1` = Spam (Unwanted Email)

Dataset Source: [Enron Spam Dataset](https://github.com/MWiechmann/enron_spam_data)

## Project Workflow

### 1. Data Loading and Exploration

- Loaded the dataset using Pandas.
- Explored dataset dimensions and column names.
- Checked missing values.
- Analysed Spam and Ham distribution.

### 2. Data Cleaning

- Handled missing subject and message values.
- Combined email subject and message.
- Converted categorical labels into numerical values.

### 3. Text Preprocessing

Applied the following NLP operations:

1. Lowercase conversion.
2. Punctuation removal.
3. Tokenization.
4. Stopword removal.
5. Stemming using Porter Stemmer.

### 4. Feature Extraction

Used TF-IDF Vectorization to convert cleaned email text into numerical features.

- Maximum Features: 5,000
- Training Data: 80%
- Testing Data: 20%

### 5. Model Training

Trained a Logistic Regression classifier using the TF-IDF features.

### 6. Model Evaluation

Evaluated the trained model using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

### 7. Web Application

Developed an interactive Streamlit application where users can paste email content and receive Spam or Ham predictions.

## Model Performance

The Logistic Regression model achieved approximately **99% accuracy** on the testing dataset.

| Metric    |  Ham | Spam |
| --------- | ---: | ---: |
| Precision | 1.00 | 0.98 |
| Recall    | 0.98 | 1.00 |
| F1-Score  | 0.99 | 0.99 |

**Note:** These classification report values are rounded to two decimal places.

## Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/AnshSingh109/spam-email-detector-nlp.git
```

### Step 2: Navigate to the Project Directory

```bash
cd spam-email-detector-nlp
```

### Step 3: Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Streamlit Application

```bash
python -m streamlit run app.py
```

The application will open in your browser, usually at:

`http://localhost:8501`

**Note:** The trained model and TF-IDF vectorizer files must be present in the `models/` directory before running the application.

## 🖥️ Application Usage

1. Open the Spam Email Detector application.
2. Paste an email into the text area.
3. Click the **Check Email** button.
4. View the classification result.

Possible results:

- Spam Email Detected
- Legitimate Email (Ham)

## Future Enhancements

Planned improvements for the next development phase:

- Deploy the application using Hugging Face Spaces.
- Add phishing email detection.
- Support multiple languages.
- Integrate Gmail API.

## Author

**Ansh Singh**

B.Tech – Computer Science and Engineering (AIML)

## Acknowledgements

- Scikit-learn Documentation
- NLTK Documentation
- Streamlit Documentation
- Enron Spam Dataset contributors

---

If you find this project interesting, consider giving the repository a ⭐!
