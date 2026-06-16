import streamlit as st
import pandas as pd
import plotly.express as px


def show_dashboard():

    st.title("🎬 AI Movie Sentiment Analysis System")

    st.write(
        """
        This application uses a Recurrent Neural Network (RNN)
        trained on the IMDB dataset to classify movie reviews
        as Positive or Negative.
        """
    )


    # Metrics
    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Dataset",
        "IMDB"
    )

    col2.metric(
        "Reviews",
        "50,000"
    )

    col3.metric(
        "Model",
        "Simple RNN"
    )


    st.markdown("---")


    # Dataset Distribution
    data = pd.DataFrame({
        "Sentiment": [
            "Positive",
            "Negative"
        ],
        "Count": [
            25000,
            25000
        ]
    })


    fig = px.pie(
        data,
        names="Sentiment",
        values="Count",
        title="IMDB Review Distribution",
        hole=0.4
    )


    st.plotly_chart(
        fig,
        use_container_width=True
    )


    st.markdown("---")


    # RNN Workflow

    st.subheader("🧠 How the RNN Works")

    st.info(
        """
        Review Text
        
        ⬇️

        Text Cleaning
        
        ⬇️

        Word Embedding
        
        ⬇️

        Simple RNN
        
        ⬇️

        Positive / Negative Prediction
        """
    )


    st.markdown("---")


    # Sample Reviews

    st.subheader("Example Reviews")


    c1, c2 = st.columns(2)


    with c1:

        st.success(
            """
            ⭐ Positive Review

            The movie was fantastic.
            The acting and story were amazing.
            """
        )


    with c2:

        st.error(
            """
            ⭐ Negative Review

            The movie was boring.
            The plot was weak and predictable.
            """
        )