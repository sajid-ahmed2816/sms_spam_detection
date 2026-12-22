import streamlit as st
import joblib
from preprocessing import preprocess_message

model = joblib.load("best_sms_spam_model.joblib")
vectorizer = joblib.load("sms_spam_vectorizer.joblib")

st.success("Model and Vectorizer loaded successfully!")
st.title("SMS Spam Detection")
st.write("Enter an SMS message to check whether it is Spam or Not Spam.")

user_message = st.text_area("Enter your SMS message")

if st.button("Predict"):
  if user_message.strip() == "":
    st.warning("Please enter an SMS message.")
  else:
    processed_message = preprocess_message(user_message)
    message_vector = vectorizer.transform([processed_message])
    prediction = model.predict(message_vector)[0]
    if prediction == 1:
      st.error("🚨 This SMS is Spam!")
    else:
      st.success("✅ This SMS is Not Spam!")