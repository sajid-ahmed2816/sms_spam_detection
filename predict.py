import joblib
from preprocessing import preprocess_message

model = joblib.load("best_sms_spam_model.joblib")
vectorizer = joblib.load("sms_spam_vectorizer.joblib")

print("Model and Vectorizer loaded successfully!")

def predict_sms(message):
  processed_message = preprocess_message(message)
  message_vector = vectorizer.transform([processed_message])
  prediction = model.predict(message_vector)[0]
  if prediction == 1:
    return "Spam"
  else:
    return "Not Spam"

test_messages = [
    "Congratulations! You have won a free prize. Call now to claim.",
    "Ok man see you at the place.",
    "URGENT! You have won a cash prize. Reply now.",
    "Hey, are we meeting for lunch today?",
    "Your account has been selected for a special reward.",
    "Can you send me the project files?",
    "FREE entry in our weekly competition. Text WIN now!",
    "I will call you when I reach home.",
    "Claim your exclusive offer before it expires.",
    "Thanks for helping me with the assignment."
]

for message in test_messages:
  result = predict_sms(message)
  print("\nMessage:", message)
  print("Prediction:", result)