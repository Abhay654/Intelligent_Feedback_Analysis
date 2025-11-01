import streamlit as st
import pandas as pd
from transformers import pipeline

st.title("🧠 Intelligent Customer Feedback Analysis")

uploaded_file = st.file_uploader("Upload CSV with feedback", type="csv")
if uploaded_file:
    df = pd.read_csv(uploaded_file)
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    classifier = pipeline("sentiment-analysis")

    df['Sentiment'] = df['feedback'].apply(lambda x: classifier(x)[0]['label'])
    df['Summary'] = df['feedback'].apply(lambda x: summarizer(x, max_length=40, min_length=10)[0]['summary_text'])
    st.write(df[['feedback', 'Sentiment', 'Summary']])
