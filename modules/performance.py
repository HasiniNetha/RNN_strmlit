import streamlit as st
import plotly.express as px
import pandas as pd

from utils import (
    load_history,
    load_metrics
)


def show_performance():

    # ==========================
    # Page Title
    # ==========================

    st.title("📈 RNN Model Performance Dashboard")

    st.write(
        """
        Analyze the training results and 
        evaluation metrics of the RNN 
        sentiment analysis model.
        """
    )


    # ==========================
    # Load Data
    # ==========================

    history = load_history()
    metrics = load_metrics()


    # ==========================
    # Final Metrics Cards
    # ==========================

    st.subheader("🎯 Final Model Metrics")


    col1, col2, col3 = st.columns(3)


    col1.metric(
        "Accuracy",
        f"{metrics['accuracy']*100:.2f}%"
    )


    col2.metric(
        "Loss",
        f"{metrics['loss']:.4f}"
    )


    col3.metric(
        "Vocabulary Size",
        "10,000 words"
    )


    st.markdown("---")


    # ==========================
    # Accuracy Graph
    # ==========================

    st.subheader("📊 Accuracy During Training")


    acc_df = pd.DataFrame(
        {
            "Epoch": list(
                range(
                    1,
                    len(history["accuracy"]) + 1
                )
            ),

            "Accuracy": history["accuracy"]
        }
    )


    fig_acc = px.line(
        acc_df,
        x="Epoch",
        y="Accuracy",
        markers=True,
        title="Training Accuracy vs Epoch"
    )


    st.plotly_chart(
        fig_acc,
        use_container_width=True
    )


    st.markdown("---")


    # ==========================
    # Loss Graph
    # ==========================

    st.subheader("📉 Loss During Training")


    loss_df = pd.DataFrame(
        {
            "Epoch": list(
                range(
                    1,
                    len(history["loss"]) + 1
                )
            ),

            "Loss": history["loss"]
        }
    )


    fig_loss = px.line(
        loss_df,
        x="Epoch",
        y="Loss",
        markers=True,
        title="Training Loss vs Epoch"
    )


    st.plotly_chart(
        fig_loss,
        use_container_width=True
    )


    st.markdown("---")


    # ==========================
    # RNN Architecture
    # ==========================

    st.subheader("🧠 RNN Architecture")


    architecture = pd.DataFrame(
        {
            "Layer": [
                "Embedding",
                "Simple RNN",
                "Dropout",
                "Dense",
                "Output"
            ],

            "Description": [
                "Transforms words into vectors",
                "Learns sequence dependencies",
                "Reduces overfitting",
                "Extracts features",
                "Binary sentiment prediction"
            ]
        }
    )


    st.table(
        architecture
    )


    st.markdown("---")


    # ==========================
    # Model Insights
    # ==========================

    st.subheader("🔍 Model Insights")


    st.info(
        """
        ✔ The RNN learns the sequence and context of words.

        ✔ Embedding converts textual information into numerical vectors.

        ✔ The final Dense layer performs binary classification.

        ✔ The model predicts whether a movie review is positive or negative.
        """
    )


    # ==========================
    # Performance Conclusion
    # ==========================

    st.success(
        """
        🎉 Model evaluation completed successfully.

        The RNN sentiment analysis model is ready 
        to classify unseen movie reviews.
        """
    )