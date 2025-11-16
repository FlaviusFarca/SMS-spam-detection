import streamlit as st
import joblib
import re


def sanitize_text(sms, stopWordsPath):
    try:
        text = str(sms)
        text = text.lower()
        text = re.sub(r'http[s]?://\S+|www\.\S+|[^\w\s]', '', text)
        tokenizeList = text.split()

        with open(stopWordsPath, 'r', encoding='utf-8') as file:
            stopWords = {line.strip() for line in file.readlines()}

        filtered = [word for word in tokenizeList if word not in stopWords]
        cleaned_text = " ".join(filtered)
        return cleaned_text
    except Exception as e:
        st.error(f"Eroare la procesarea textului: {e}")
        return ""

try:
    vectorizer = joblib.load('tfidf_vectorizer.joblib')
    model = joblib.load('spam_model.joblib')
except Exception as e:
    st.error(f"Eroare la încărcarea modelelor: {e}")
    st.stop()

STOPWORDS_PATH = r'D:\smsDetection\stopwords.txt'

st.title("Detector de Spam SMS")
st.write("Acesta este un model LinearSVC antrenat pe datele SMS Spam.")

user_input = st.text_area("Introdu un mesaj SMS pentru a-l testa:", "Type your message here...")

if st.button("Clasifică Mesajul"):
    if user_input:
        cleaned_text = sanitize_text(user_input, STOPWORDS_PATH)

        vector_input = vectorizer.transform([cleaned_text])

        prediction = model.predict(vector_input)

        if prediction[0] == 1:
            st.error("🚨 Acesta este SPAM! 🚨")
        else:
            st.success("✅ Acesta este un mesaj normal (Ham). ✅")
    else:
        st.warning("Te rog introdu un mesaj.")