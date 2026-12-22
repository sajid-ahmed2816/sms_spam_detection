# Research Questions – SMS Spam Detection Using NLP

## 1. What is Natural Language Processing (NLP)?

Natural Language Processing (NLP) is a branch of Artificial Intelligence (AI) that enables computers to process, analyze, understand, and generate human language.

NLP helps machines work with text and speech in a meaningful way.

**Real-world examples:**

- Spam email and SMS detection.
- Chatbots and virtual assistants.
- Language translation.
- Sentiment analysis.
- Text summarization.
- Speech recognition.

**Example:**

When a user receives an SMS saying:

"Congratulations! You have won a free prize. Call now!"

An NLP-based spam detection system analyzes the text and identifies patterns that may indicate spam.

## 2. How do machines understand and process text?

Machines cannot directly understand human language like humans do. They process text by converting it into numerical representations that Machine Learning algorithms can analyze.

A typical NLP workflow includes:

1. **Text Collection:** Collect textual data such as SMS messages.
2. **Preprocessing:** Clean text by removing unnecessary characters, punctuation, and common words.
3. **Tokenization:** Split text into individual words or tokens.
4. **Feature Extraction:** Convert text into numerical representations using techniques such as Bag of Words or TF-IDF.
5. **Model Training:** Train a Machine Learning algorithm using numerical features.
6. **Prediction:** Use the trained model to classify new text.

**Example:**

Original text:

"I love Machine Learning"

After tokenization:

`["i", "love", "machine", "learning"]`

A vectorizer converts these tokens into numerical features that a Machine Learning model can process.

## 3. What is Tokenization?

Tokenization is an NLP technique that divides text into smaller units called tokens.

Tokens can be words, characters, or subwords, depending on the tokenization method.

**Example:**

Original sentence:

"Hello, how are you today?"

Word-level tokens:

`["Hello", "how", "are", "you", "today"]`

Tokenization makes it easier to analyze individual words and process textual information.

In this project, word-level tokenization was performed using Python's `split()` method.

## 4. What are Stopwords, Stemming, and Lemmatization?

These are common NLP preprocessing techniques used to clean and normalize text.

### Stopwords

Stopwords are common words that often carry limited information for a particular text analysis task.

Examples include:

- the
- is
- are
- a
- an
- and

**Example:**

Original sentence:

"I am going to the market"

After stopword removal:

`["going", "market"]`

In this project, English stopwords were removed using NLTK.

### Stemming

Stemming reduces words to their root-like forms by removing prefixes or suffixes.

Examples:

| Original Word | Stemmed Word |
|---|---|
| playing | play |
| connected | connect |
| studies | studi |
| running | run |

Stemming does not always produce a valid dictionary word.

In this project, PorterStemmer from NLTK was used.

### Lemmatization

Lemmatization converts words into their meaningful dictionary base forms, called lemmas.

Examples:

| Original Word | Lemmatized Word |
|---|---|
| running | run |
| better | good |
| studies | study |
| cars | car |

Unlike stemming, lemmatization considers vocabulary and linguistic context.

### Difference Between Stemming and Lemmatization

| Stemming | Lemmatization |
|---|---|
| Removes word endings using rules | Finds dictionary base forms |
| Usually faster | Usually more computationally expensive |
| May produce non-dictionary words | Produces meaningful dictionary words |
| Example: studies → studi | Example: studies → study |

## 5. What is the difference between Bag of Words and TF-IDF?

Both Bag of Words and TF-IDF are feature extraction techniques that convert text into numerical representations.

### Bag of Words (BoW)

Bag of Words represents text based on the frequency of words.

It creates a vocabulary and counts how many times each word appears in a document.

**Example:**

Documents:

- "I love Python"
- "I love Machine Learning"

Vocabulary:

`["i", "love", "python", "machine", "learning"]`

Numerical representation:

| Document | i | love | python | machine | learning |
|---|---:|---:|---:|---:|---:|
| Document 1 | 1 | 1 | 1 | 0 | 0 |
| Document 2 | 1 | 1 | 0 | 1 | 1 |

### TF-IDF

TF-IDF stands for Term Frequency–Inverse Document Frequency.

It measures the importance of a word in a document relative to how frequently that word appears across the entire document collection.

A word that appears frequently in one document but rarely in other documents may receive a higher TF-IDF score.

### Main Differences

| Bag of Words | TF-IDF |
|---|---|
| Uses word counts | Uses weighted scores |
| Does not consider document frequency | Considers document frequency |
| Simple numerical representation | Importance-based representation |
| Repeated words increase counts | Common words across documents receive lower importance |

In this project, both methods were implemented and compared to understand their impact on Spam Detection performance.

## 6. Why is Naive Bayes commonly used for Spam Detection?

Naive Bayes is a Machine Learning classification algorithm based on Bayes' Theorem.

It calculates the probability that a message belongs to a particular class based on the words present in that message.

It is commonly used for Spam Detection because:

1. It works well with text classification problems.
2. It is computationally efficient.
3. It handles high-dimensional text features effectively.
4. It can perform well with relatively small datasets.
5. Multinomial Naive Bayes is particularly suitable for word-frequency features such as Bag of Words.

**Example:**

Suppose an SMS contains words such as:

"FREE", "WIN", "PRIZE", and "CLAIM".

Naive Bayes uses patterns learned from training messages to estimate whether the message is more likely to be Spam or Ham.

It compares the probabilities of the possible classes and predicts the most likely category.

## 7. What is the purpose of a Text Vectorizer?

A text vectorizer converts textual information into numerical features that Machine Learning algorithms can understand.

Most traditional Machine Learning algorithms cannot directly process raw text.

A vectorizer solves this problem by transforming words and documents into numerical matrices.

Common text vectorizers include:

- CountVectorizer
- TfidfVectorizer

**Example:**

Text:

"I love Python"

A CountVectorizer might generate the following vocabulary:

`["i", "love", "python"]`

Numerical representation:

`[1, 1, 1]`

The resulting numerical features can then be passed to Machine Learning algorithms such as Naive Bayes, Logistic Regression, and SVM.

In this project, CountVectorizer and TfidfVectorizer were used to convert SMS messages into numerical representations.

## 8. Why should testing data contain messages that were not used during training?

Testing data should contain unseen messages because the purpose of Machine Learning is to predict outcomes for new data, not simply memorize training examples.

If the same messages are used for both training and testing, the evaluation may give misleadingly high performance.

Testing on unseen data helps measure how well a model generalizes to new examples.

**Example:**

Suppose a model is trained using 4,135 SMS messages and tested using 1,034 different SMS messages.

The model has not learned directly from those testing messages.

Its predictions can therefore provide a more realistic evaluation of its ability to classify unseen messages.

This project used an 80:20 train-test split with stratification.

The vectorizers were fitted only on training messages and then used to transform testing messages. This also helped prevent data leakage.

## Conclusion

These eight research questions explain the fundamental NLP concepts used in the SMS Spam Detection project.

Understanding these concepts provides a foundation for building practical NLP applications such as spam filters, chatbots, sentiment analysis systems, and text classification solutions.