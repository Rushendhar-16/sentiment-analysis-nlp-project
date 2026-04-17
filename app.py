import streamlit as st
from bert_sentiment import predict_sentiment

st.set_page_config(page_title="BERT Sentiment Analyzer", layout="centered")

st.title("🤖 BERT Sentiment Analysis (Industry Level)")

text = st.text_area("Enter Review")

if st.button("Analyze"):
    if text.strip():
        result = predict_sentiment(text)

        if "Positive" in result:
            st.success(result)
        elif "Negative" in result:
            st.error(result)
        elif "Mixed" in result:
            st.warning(result)
        elif "Neutral" in result:
            st.info(result)
        else:
            st.warning(result)
    else:
        st.warning("Please enter text")