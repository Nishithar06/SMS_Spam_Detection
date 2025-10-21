import streamlit as st
import pickle
import re
with open('spam_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)
MODEL_ACCURACY = 97.8
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)  # remove punctuation and numbers
    return text
st.set_page_config(page_title="Email/SMS Spam Detection", page_icon="📧")
st.title("Email/SMS Spam Detection")
st.write(f"Model Accuracy on Test Data: **{MODEL_ACCURACY:.2f}%**")
user_input = st.text_area("Enter your email/SMS text here:")
if st.button("Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text!")
    else:
        clean_input = clean_text(user_input)
        vec = vectorizer.transform([clean_input])
        prediction = model.predict(vec)[0]
        prob = model.predict_proba(vec)[0]
        if prediction == "spam":
            st.error(f"⚠️ This is a SPAM message!")
        else:
            st.success(f"✅ This is a HAM (not spam) message!")
        st.write(f"**Spam Probability:** {prob[1]*100:.2f}%")
        st.write(f"**Ham Probability:** {prob[0]*100:.2f}%")
