import streamlit as st
from utils import predict_sentiment


def show_prediction():

    st.title("🎯 Movie Sentiment Predictor")

    st.write(
        """
        Enter a movie review below and let the RNN model
        predict whether the sentiment is Positive or Negative.
        """
    )

    st.markdown("---")


    # Text Input
    review = st.text_area(
        "Enter your movie review",
        height=180,
        placeholder="Example: This movie was amazing. The acting was excellent..."
    )


    # Sample Reviews
    col1, col2 = st.columns(2)

    with col1:
        if st.button("😊 Positive Example"):
            st.session_state.sample = (
                "This movie was fantastic. The acting and story were excellent."
            )

    with col2:
        if st.button("😞 Negative Example"):
            st.session_state.sample = (
                "This movie was boring. The plot was weak and the acting was terrible."
            )


    st.markdown("---")


    if st.button(
        "🧠 Analyze Review",
        use_container_width=True
    ):

        if review.strip() == "":
            st.warning("Please enter a review.")

        else:

            sentiment, confidence, probability = predict_sentiment(review)


            if "Positive" in sentiment:

                st.success(
                    f"""
                    ## 😊 Positive Review

                    Confidence: {confidence:.2f}%
                    """
                )

            else:

                st.error(
                    f"""
                    ## 😞 Negative Review

                    Confidence: {confidence:.2f}%
                    """
                )


            st.progress(
                float(confidence / 100)
            )


            st.subheader("Prediction Probability")


            c1, c2 = st.columns(2)


            c1.metric(
                "Positive",
                f"{probability*100:.2f}%"
            )


            c2.metric(
                "Negative",
                f"{(1-probability)*100:.2f}%"
            )