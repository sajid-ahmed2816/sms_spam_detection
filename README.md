# SMS Spam Detection Using NLP

## Project Overview

This project focuses on building a Machine Learning-based SMS Spam Detection system using Natural Language Processing (NLP).

The system analyzes SMS messages and classifies them into two categories:

- **Spam:** Unwanted, fraudulent, or promotional messages.
- **Ham (Not Spam):** Legitimate messages.

The project covers the complete NLP and Machine Learning workflow, including text preprocessing, exploratory data analysis, feature extraction, model training, evaluation, and deployment through a Streamlit web application.

Users can enter custom SMS messages into the web application and receive instant Spam or Not Spam predictions.

## Project Objectives

- Understand and explore the SMS Spam Collection dataset.
- Apply NLP techniques to clean and preprocess text messages.
- Analyze common words and patterns in Spam and Ham messages.
- Generate numerical features using Bag of Words and TF-IDF.
- Train and compare multiple Machine Learning algorithms.
- Evaluate models using Accuracy, Precision, Recall, and F1-score.
- Save the best-performing model and vectorizer using Joblib.
- Develop a Python prediction script.
- Build an interactive Streamlit application for real-time predictions.

## Dataset

**Dataset:** SMS Spam Collection Dataset

**Source:** UCI Machine Learning Repository

**Dataset Link:** https://archive.ics.uci.edu/dataset/228/sms+spam+collection

The original dataset contains 5,572 SMS messages with two columns:

| Column | Description |
|---|---|
| label | Message category (ham or spam) |
| message | Original SMS text |

After removing 403 exact duplicate rows, the cleaned dataset contains 5,169 messages.

### Class Distribution

| Category | Messages | Percentage |
|---|---:|---:|
| Ham | 4,516 | 87.37% |
| Spam | 653 | 12.63% |
| **Total** | **5,169** | **100%** |

The dataset is imbalanced because legitimate messages significantly outnumber spam messages.

## Technologies and Libraries

- **Python** – Main programming language.
- **Pandas** – Dataset loading and manipulation.
- **NumPy** – Numerical operations.
- **Matplotlib** – Data visualization.
- **Seaborn** – Statistical visualization.
- **NLTK** – Text preprocessing, stopword removal, and stemming.
- **Scikit-learn** – Feature extraction, Machine Learning algorithms, and evaluation.
- **WordCloud** – Word cloud visualizations.
- **Joblib** – Saving and loading trained models.
- **Streamlit** – Interactive web application.
- **Jupyter Notebook** – Development and experimentation.

## Project Workflow

### 1. Data Collection and Understanding

- Downloaded the SMS Spam Collection dataset from UCI.
- Loaded the dataset using Pandas.
- Inspected dataset dimensions, data types, and missing values.
- Identified and removed exact duplicate records.
- Analyzed Spam and Ham distribution.
- Explored frequently occurring words in both categories.

### 2. Text Preprocessing

Applied the following NLP preprocessing techniques:

1. Converted all messages into lowercase.
2. Removed punctuation and special characters.
3. Removed standalone numerical values.
4. Removed extra whitespace.
5. Tokenized messages into individual words.
6. Removed common English stopwords using NLTK.
7. Applied Porter Stemming to reduce words to their root-like forms.
8. Combined processed tokens into cleaned text messages.

The final processed messages were stored in the `processed_message` column.

### 3. Exploratory Data Analysis (EDA)

Performed exploratory analysis to understand the differences between Spam and Ham messages.

Visualizations include:

- Spam and Ham distribution count plot.
- Most frequent Spam words.
- Most frequent Ham words.
- Spam Word Cloud.
- Ham Word Cloud.

Some frequently occurring Spam words include:

`call`, `free`, `txt`, `text`, `mobile`, `claim`, and `prize`.

Some frequently occurring Ham words include:

`u`, `go`, `get`, `come`, `ok`, `know`, and `love`.

### 4. Feature Extraction

Converted text messages into numerical representations using two techniques.

**Bag of Words (BoW)**

- Implemented using `CountVectorizer`.
- Represents messages through word frequency.
- Generated 6,683 unique word features during exploratory analysis.

**TF-IDF**

- Implemented using `TfidfVectorizer`.
- Assigns importance scores to words based on their frequency across documents.
- Helps give relatively more importance to informative words.

Both techniques were compared to understand how textual data can be converted into numerical features for Machine Learning.

For model training, vectorizers were fitted only on the training data to prevent data leakage.

### 5. Machine Learning Models

Three Machine Learning algorithms were trained and evaluated using both BoW and TF-IDF features.

**Algorithms:**

1. Multinomial Naive Bayes
2. Logistic Regression
3. Support Vector Machine (LinearSVC)

This produced six model combinations:

- Naive Bayes + BoW
- Naive Bayes + TF-IDF
- Logistic Regression + BoW
- Logistic Regression + TF-IDF
- SVM + BoW
- SVM + TF-IDF

### 6. Model Evaluation

The dataset was divided into:

- Training data: 80% (4,135 messages)
- Testing data: 20% (1,034 messages)

Used stratified train-test splitting to maintain class distribution.

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

### Model Comparison Results

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Naive Bayes + BoW | 98.16% | 93.08% | 92.37% | 92.72% |
| Naive Bayes + TF-IDF | 96.42% | 100.00% | 71.76% | 83.56% |
| Logistic Regression + BoW | 97.78% | 98.21% | 83.97% | 90.53% |
| Logistic Regression + TF-IDF | 96.23% | 96.00% | 73.28% | 83.12% |
| SVM + BoW | **98.36%** | 97.50% | 89.31% | **93.23%** |
| SVM + TF-IDF | 98.16% | 96.67% | 88.55% | 92.43% |

**Best Model: Support Vector Machine (SVM) with Bag of Words**

The SVM + BoW combination achieved the highest accuracy of 98.36% and F1-score of 93.23% among the six tested combinations.

It was selected as the final model.

### Confusion Matrix

The selected SVM + BoW model produced the following confusion matrix:

| | Predicted Ham | Predicted Spam |
|---|---:|---:|
| Actual Ham | 900 | 3 |
| Actual Spam | 14 | 117 |

- True Negatives: 900
- False Positives: 3
- False Negatives: 14
- True Positives: 117

The model correctly classified most legitimate and spam messages, although some spam messages were still missed.

## 7. Model Saving

The best-performing SVM model and its corresponding BoW vectorizer were saved separately using Joblib.

**Saved Files:**

- `best_sms_spam_model.joblib`
- `sms_spam_vectorizer.joblib`

These files allow predictions without retraining the model every time.

## 8. Python Prediction Script

Developed `predict.py` to accept custom SMS messages and classify them using the saved model.

The script:

1. Loads the trained model.
2. Loads the saved vectorizer.
3. Preprocesses the input SMS.
4. Converts the processed message into numerical features.
5. Generates a prediction.
6. Displays Spam or Not Spam.

### Example Predictions

| SMS Message | Prediction |
|---|---|
| Congratulations! You have won a free prize. Call now to claim. | Spam |
| Ok man see you at the place. | Not Spam |
| URGENT! You have won a cash prize. Reply now. | Spam |
| Hey, are we meeting for lunch today? | Not Spam |
| I will call you when I reach home. | Not Spam |

Ten custom messages were tested that were not part of the training dataset. These tests demonstrated the prediction functionality, but their ground-truth labels were not independently verified.

## 9. Streamlit Web Application

Developed an interactive web application using Streamlit.

### Features

- Text area for entering SMS messages.
- Predict button for classification.
- Real-time message preprocessing.
- Spam and Not Spam predictions.
- Red warning display for Spam messages.
- Green success display for Not Spam messages.

### Run the Application

```bash
py -m streamlit run app.py
```

The application opens in a local browser.

## Project Structure

```text
task7/
│
├── dataset/
│   └── SMSSpamCollection
│
├── sms_spam_detection.ipynb
│
├── preprocessing.py
├── predict.py
├── app.py
│
├── best_sms_spam_model.joblib
├── sms_spam_vectorizer.joblib
│
├── README.md
├── requirements.txt
│
└── ML_Report.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/sajid-ahmed2816/sms_spam_detection
```

### 2. Navigate to the Project Directory

```bash
cd <YOUR_FOLDER_NAME>
```

### 3. Install Dependencies

```bash
py -m pip install -r requirements.txt
```

### 4. Download NLTK Stopwords

Run the following Python commands:

```python
import nltk
nltk.download("stopwords")
```

### 5. Run the Prediction Script

```bash
py predict.py
```

### 6. Run the Streamlit Application

```bash
py -m streamlit run app.py
```

## Research Questions

The project also explores the following NLP concepts:

1. What is Natural Language Processing (NLP)?
2. How do machines understand and process text?
3. What is tokenization?
4. What are stopwords, stemming, and lemmatization?
5. What is the difference between Bag of Words and TF-IDF?
6. Why is Naive Bayes commonly used for spam detection?
7. What is the purpose of a text vectorizer?
8. Why should testing data contain messages that were not used during training?

## Key Learnings

Through this project, I gained practical experience in:

- Understanding and processing textual datasets.
- Applying NLP preprocessing techniques.
- Performing text-based exploratory data analysis.
- Creating Word Clouds and frequency visualizations.
- Converting text into numerical features.
- Training and comparing multiple Machine Learning algorithms.
- Evaluating classification models using multiple metrics.
- Understanding class imbalance and data leakage.
- Saving and loading trained ML models.
- Building a practical NLP-based prediction application using Streamlit.

## Limitations

- The model was trained on the SMS Spam Collection dataset and may not generalize perfectly to all types of modern spam messages.
- Some spam-like messages may be classified as Not Spam.
- The model relies on the vocabulary and patterns learned during training.
- Custom test messages were not independently labeled, so their predictions do not establish additional accuracy.

## Conclusion

This project demonstrates an end-to-end SMS Spam Detection system using Natural Language Processing and Machine Learning.

Six model combinations were trained and compared, with SVM using Bag of Words achieving the best overall results.

The selected model was saved using Joblib and integrated into a Python prediction script and Streamlit web application.

This project provided practical experience in building an NLP-based Machine Learning solution, from raw text processing to interactive application development.
