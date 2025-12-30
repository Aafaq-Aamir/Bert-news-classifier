import streamlit as st
from transformers import pipeline

st.title("📰 News Topic Classifier (BERT)")

classifier = pipeline(
    "text-classification",
    model="bert-base-uncased",
    tokenizer="bert-base-uncased"
)

text = st.text_input("Enter a news headline:")

if text:
    prediction = classifier(text)
    st.write("Prediction:", prediction)
