# Sentiment-Analysis
import streamlit as st
import re
import nltk

from nltk.sentiment import SentimentIntensityAnalyzer

# Download sentiment analysis data
nltk.download("vader_lexicon", quiet=True)

st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="😊"
)

st.title("😊 Sentiment Analysis System")

st.write(
    "Analyze text and identify its emotional meaning "
    "using Natural Language Processing."
)

# Initialize analyzer
sia = SentimentIntensityAnalyzer()

# Text input
user_text = st.text_area(
    "Enter Your Text or Review",
    placeholder="Example: This product is amazing!"
)

if st.button("Analyze Sentiment"):

    if user_text.strip():

        # Clean text
        clean_text = re.sub(
            r'\s+', ' ', user_text
        ).strip()

        # Analyze sentiment
        scores = sia.polarity_scores(clean_text)

        compound = scores["compound"]

        # Classify sentiment
        if compound >= 0.05:
            sentiment = "Positive 😊"

        elif compound <= -0.05:
            sentiment = "Negative 😞"

        else:
            sentiment = "Neutral 😐"

        # Display results
        st.subheader("Analysis Results")

        st.success(
            f"Predicted Sentiment: {sentiment}"
        )

        st.write("### Sentiment Scores")

        st.write(
            f"Positive: {scores['pos']:.2f}"
        )

        st.write(
            f"Negative: {scores['neg']:.2f}"
        )

        st.write(
            f"Neutral: {scores['neu']:.2f}"
        )

        st.write(
            f"Compound Score: {compound:.2f}"
        )

    else:
        st.warning("Please enter some text.")
