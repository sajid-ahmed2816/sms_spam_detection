import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

def preprocess_message(text):
  text = text.lower()
  text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
  text = re.sub(r"\b\d+\b", "", text)
  text = re.sub(r"\s+", " ", text).strip()
  tokens = text.split()
  stop_words = set(stopwords.words("english"))
  tokens = [word for word in tokens if word not in stop_words]
  stemmer = PorterStemmer()
  tokens = [stemmer.stem(word) for word in tokens]
  return " ".join(tokens)

if __name__ == "__main__":

  sample_message = "Congratulations! You have won a FREE prize of $1000. Call NOW!"

  processed = preprocess_message(sample_message)

  print("Original Message:", sample_message)
  print("Processed Message:", processed)