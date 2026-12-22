# SMS Spam Detection – Machine Learning Report

## 1. Introduction

The objective of this project is to develop an SMS Spam Detection system using Natural Language Processing (NLP) and Machine Learning.

The system classifies SMS messages into two categories:

- Ham: Legitimate messages.
- Spam: Unwanted or promotional messages.

The project explores text preprocessing, feature extraction, model training, evaluation, and practical deployment.

## 2. Dataset Analysis

The SMS Spam Collection dataset was obtained from the UCI Machine Learning Repository.

### Dataset Summary

| Property | Value |
|---|---:|
| Original records | 5,572 |
| Original columns | 2 |
| Exact duplicate rows removed | 403 |
| Final records | 5,169 |
| Missing values | 0 |

### Class Distribution

| Category | Count | Percentage |
|---|---:|---:|
| Ham | 4,516 | 87.37% |
| Spam | 653 | 12.63% |

### Observations

1. The dataset contains significantly more Ham messages than Spam messages.
2. The dataset is imbalanced, with Ham messages representing approximately 87.37%.
3. Spam messages frequently contain promotional words such as call, free, txt, and prize.
4. Ham messages commonly contain conversational words such as u, go, come, and know.
5. Removing exact duplicate records reduced repeated examples in the dataset.

## 3. Text Preprocessing

The following preprocessing operations were applied:

1. Lowercasing – converted all text into lowercase.
2. Punctuation Removal – removed punctuation and special characters.
3. Number Handling – removed standalone numerical values while retaining combined alphanumeric patterns.
4. Whitespace Cleaning – removed unnecessary spaces.
5. Tokenization – split messages into individual words.
6. Stopword Removal – removed common English words using NLTK.
7. Stemming – applied PorterStemmer to reduce words to root-like forms.

### Example

**Original Message:**

Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question.

**Processed Message:**

free entri wkli comp win fa cup final tkt 21st may text fa receiv entri question

### Observations

- Lowercasing maintained consistency.
- Removing punctuation reduced unnecessary text variations.
- Stopword removal reduced common words.
- Stemming grouped related word forms.
- Preprocessing made messages more suitable for feature extraction.

## 4. Exploratory Data Analysis

EDA was performed to understand the vocabulary and patterns in Spam and Ham messages.

### Frequent Spam Words

Some frequently occurring words were:

- call
- free
- txt
- text
- mobil
- stop
- repli
- claim
- prize
- cash

### Frequent Ham Words

Some frequently occurring words were:

- u
- go
- get
- come
- ok
- call
- like
- know
- love
- time

### EDA Observations

1. The word "call" appeared 332 times in Spam messages.
2. The word "u" appeared 930 times in Ham messages.
3. Spam messages commonly contained promotional and mobile-service-related vocabulary.
4. Ham messages generally contained everyday conversational vocabulary.
5. Some words appeared in both categories, so individual words alone cannot reliably determine whether a message is Spam.
6. Word Clouds provided a visual representation of frequently occurring words in both categories.

## 5. Feature Extraction

Two feature extraction techniques were implemented.

### Bag of Words (BoW)

Implemented using `CountVectorizer`.

- Converts text into numerical word-frequency representations.
- Each feature represents a word in the vocabulary.
- Values indicate how frequently words appear in a message.

### TF-IDF

Implemented using `TfidfVectorizer`.

- Converts text into numerical importance scores.
- Considers word frequency and document frequency.
- Gives relatively more importance to informative words.

### Comparison

| Feature | Bag of Words | TF-IDF |
|---|---|---|
| Representation | Word counts | Importance scores |
| Word frequency | Yes | Yes |
| Document frequency | No | Yes |
| Interpretation | Simple counts | Weighted scores |
| Main purpose | Frequency-based features | Importance-based features |

Both methods generated 6,683 features during exploratory analysis.

For final model training, vectorizers were fitted only on training data and then used to transform testing data. This helped prevent data leakage.

## 6. Machine Learning Models

Three algorithms were trained:

1. Multinomial Naive Bayes
2. Logistic Regression
3. Support Vector Machine (LinearSVC)

Each algorithm was trained with both BoW and TF-IDF features.

### Train-Test Split

| Dataset | Records |
|---|---:|
| Training | 4,135 |
| Testing | 1,034 |

The dataset was divided using an 80:20 split with stratification to preserve class proportions.

## 7. Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score

All Spam-class precision, recall, and F1-score values use Spam as the positive class.

### Model Comparison

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Naive Bayes + BoW | 98.16% | 93.08% | 92.37% | 92.72% |
| Naive Bayes + TF-IDF | 96.42% | 100.00% | 71.76% | 83.56% |
| Logistic Regression + BoW | 97.78% | 98.21% | 83.97% | 90.53% |
| Logistic Regression + TF-IDF | 96.23% | 96.00% | 73.28% | 83.12% |
| SVM + BoW | **98.36%** | 97.50% | 89.31% | **93.23%** |
| SVM + TF-IDF | 98.16% | 96.67% | 88.55% | 92.43% |

### Best Model Selection

Support Vector Machine with Bag of Words was selected as the best overall model.

Reasons:

- Highest accuracy: 98.36%.
- Highest F1-score: 93.23%.
- Strong Spam precision: 97.50%.
- Good balance between precision and recall.

Naive Bayes with BoW achieved a higher Spam recall of 92.37%, compared with 89.31% for SVM with BoW. However, SVM with BoW achieved better overall accuracy and F1-score.

## 8. Confusion Matrix

The selected SVM + BoW model produced the following results:

| | Predicted Ham | Predicted Spam |
|---|---:|---:|
| Actual Ham | 900 | 3 |
| Actual Spam | 14 | 117 |

### Interpretation

- True Negative (900): Ham messages correctly classified as Ham.
- False Positive (3): Ham messages incorrectly classified as Spam.
- False Negative (14): Spam messages incorrectly classified as Ham.
- True Positive (117): Spam messages correctly classified as Spam.

The model correctly classified 117 out of 131 actual Spam messages in the test dataset.

### Classification Report

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Ham | 0.98 | 1.00 | 0.99 |
| Spam | 0.97 | 0.89 | 0.93 |

## 9. Practical Implementation

The selected model and vectorizer were saved separately using Joblib.

Files:

- `best_sms_spam_model.joblib`
- `sms_spam_vectorizer.joblib`

A separate preprocessing implementation was created in `preprocessing.py`.

The `predict.py` script loads the saved model and vectorizer, preprocesses custom SMS messages, and generates predictions.

Ten custom messages not included in the training dataset were tested.

These tests verified that the prediction script could process different inputs and return Spam or Not Spam classifications. Their actual labels were not independently verified, so they were not used to calculate additional accuracy.

## 10. Streamlit Application

An interactive application was developed using Streamlit.

### Application Features

- SMS text input.
- Predict button.
- Automatic text preprocessing.
- Numerical feature extraction.
- Machine Learning prediction.
- Red result message for Spam.
- Green result message for Not Spam.

The application was successfully launched and tested.

Two example tests produced the expected results:

| Input | Prediction |
|---|---|
| Congratulations! You have won a free prize. Call now to claim. | Spam |
| Hey, are we meeting for lunch today? | Not Spam |

## 11. Limitations

1. The model was trained on a specific SMS dataset and may not generalize perfectly to modern spam messages.
2. Some spam-like messages may be classified as Ham.
3. The model depends on the vocabulary and patterns learned during training.
4. The ten custom test messages were not independently labeled.
5. Further testing on additional labeled datasets would help evaluate real-world generalization.

## 12. Conclusion

This project successfully demonstrates an end-to-end SMS Spam Detection system using NLP and Machine Learning.

Six model combinations were trained and compared. SVM with Bag of Words achieved the best overall performance, with 98.36% accuracy and a 93.23% F1-score.

The selected model was saved using Joblib and integrated into a Python prediction script and a working Streamlit application.

The project provided practical experience in text preprocessing, feature extraction, classification, model evaluation, and deploying a Machine Learning application.