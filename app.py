import streamlit as st
import pandas as pd
import numpy as np
from spam_detector import SpamDetector
from data_loader import DataLoader

# Page configuration
st.set_page_config(
    page_title="Spam Email Detector",
    page_icon="📧",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stAlert {
        margin-top: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'detector' not in st.session_state:
    st.session_state.detector = None
    st.session_state.metrics = None
    st.session_state.trained = False

# Title
st.title("📧 Spam Email Detector")
st.markdown("### Using Machine Learning to Classify Emails")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("ℹ️ About")
    st.markdown("""
    This spam detector uses:
    - **Algorithm**: Naive Bayes Classifier
    - **Features**: TF-IDF Vectorization
    - **Libraries**: scikit-learn, NLTK, pandas
    - **Dataset**: Sample emails (Enron/SpamAssassin style)
    """)

    st.markdown("---")

    st.header("🎯 Model Training")

    if st.button("Train Model", type="primary", use_container_width=True):
        with st.spinner("Training model... Please wait."):
            try:
                detector, metrics, test_data = SpamDetector.load_and_train_model()
                st.session_state.detector = detector
                st.session_state.metrics = metrics
                st.session_state.trained = True
                st.success("✅ Model trained successfully!")
                st.rerun()
            except Exception as e:
                st.error(f"❌ Error training model: {str(e)}")

    if st.session_state.trained:
        st.success("✅ Model is trained and ready!")
    else:
        st.warning("⚠️ Please train the model first")

# Main content
if st.session_state.trained:
    # Display metrics
    st.header("📊 Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    metrics = st.session_state.metrics

    with col1:
        st.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    with col2:
        st.metric("Precision", f"{metrics['precision']:.2%}")
    with col3:
        st.metric("Recall", f"{metrics['recall']:.2%}")
    with col4:
        st.metric("F1 Score", f"{metrics['f1_score']:.2%}")

    # Confusion Matrix
    st.subheader("Confusion Matrix")
    cm = metrics['confusion_matrix']
    cm_df = pd.DataFrame(
        cm,
        index=['Actual Ham', 'Actual Spam'],
        columns=['Predicted Ham', 'Predicted Spam']
    )
    st.dataframe(cm_df, use_container_width=True)

    st.markdown("---")

    # Email classification
    st.header("🔍 Test Email Classification")

    # Example emails
    example_emails = {
        "Select an example...": "",
        "Spam Example 1": "Congratulations! You've won $1,000,000! Click here to claim your prize now!",
        "Spam Example 2": "URGENT: Your account will be suspended. Verify your information immediately by clicking this link.",
        "Spam Example 3": "Make money fast! Work from home and earn $5000 per week guaranteed!",
        "Spam Example 4": "You have been selected for a special offer. Limited time only!",
        "Spam Example 5": "Free perfume! Buy now and get 50% discount on all products.",
        "Ham Example 1": "Hi, can we schedule a meeting tomorrow at 2pm to discuss the project timeline?",
        "Ham Example 2": "Your order #12345 has been shipped and will arrive in 3-5 business days. Thank you for your purchase.",
        "Ham Example 3": "Thanks for your email. I've reviewed the document and have some feedback to share.",
        "Ham Example 4": "Reminder: Team standup meeting is at 10am today in conference room B.",
        "Ham Example 5": "Please find attached the quarterly report for your review."
    }

    selected_example = st.selectbox("Choose an example email:", list(example_emails.keys()))

    # Text input
    email_text = st.text_area(
        "Enter email text to classify:",
        value=example_emails[selected_example],
        height=150,
        placeholder="Paste or type an email here..."
    )

    col1, col2 = st.columns([1, 4])

    with col1:
        classify_button = st.button("Classify Email", type="primary", use_container_width=True)

    if classify_button and email_text:
        try:
            # Predict
            predictions, probabilities = st.session_state.detector.predict(email_text)
            prediction = predictions[0]
            spam_prob = probabilities[0][1]
            ham_prob = probabilities[0][0]

            # Display results
            st.markdown("### 📋 Classification Result")

            if prediction == 1:
                st.error(f"🚨 **SPAM DETECTED**")
                st.progress(spam_prob)
                st.markdown(f"**Spam Probability:** {spam_prob:.2%}")
            else:
                st.success(f"✅ **LEGITIMATE EMAIL (HAM)**")
                st.progress(ham_prob)
                st.markdown(f"**Ham Probability:** {ham_prob:.2%}")

            # Probability breakdown
            st.markdown("### 📈 Probability Breakdown")
            prob_df = pd.DataFrame({
                'Class': ['Ham (Legitimate)', 'Spam'],
                'Probability': [ham_prob, spam_prob]
            })
            st.bar_chart(prob_df.set_index('Class'))

        except Exception as e:
            st.error(f"❌ Error classifying email: {str(e)}")

    elif classify_button and not email_text:
        st.warning("⚠️ Please enter an email text to classify")

    st.markdown("---")

    # Batch classification
    with st.expander("📦 Batch Classification (Multiple Emails)"):
        st.markdown("Upload or paste multiple emails (one per line)")

        batch_text = st.text_area(
            "Enter multiple emails (one per line):",
            height=200,
            placeholder="Email 1\nEmail 2\nEmail 3..."
        )

        if st.button("Classify Batch", use_container_width=True):
            if batch_text:
                emails = [email.strip() for email in batch_text.split('\n') if email.strip()]

                if emails:
                    try:
                        predictions, probabilities = st.session_state.detector.predict(emails)

                        results_df = pd.DataFrame({
                            'Email': emails,
                            'Classification': [st.session_state.detector.get_prediction_label(p) for p in predictions],
                            'Spam Probability': [prob[1] for prob in probabilities],
                            'Ham Probability': [prob[0] for prob in probabilities]
                        })

                        st.dataframe(results_df, use_container_width=True)

                        # Summary
                        spam_count = sum(predictions)
                        ham_count = len(predictions) - spam_count

                        col1, col2 = st.columns(2)
                        with col1:
                            st.metric("Total Spam", spam_count)
                        with col2:
                            st.metric("Total Ham", ham_count)

                    except Exception as e:
                        st.error(f"❌ Error in batch classification: {str(e)}")
                else:
                    st.warning("⚠️ No valid emails found")
            else:
                st.warning("⚠️ Please enter emails to classify")

else:
    # Welcome message
    st.info("👈 Please train the model using the sidebar to get started!")

    st.markdown("""
    ## How to Use This App

    1. **Train the Model**: Click the "Train Model" button in the sidebar
    2. **View Performance**: Check the model's accuracy and metrics
    3. **Test Emails**: Enter any email text to classify as spam or legitimate
    4. **Batch Processing**: Use the batch classification feature for multiple emails

    ## Features

    - 🤖 Machine Learning powered classification
    - 📊 Real-time performance metrics
    - 🔍 Single and batch email classification
    - 📈 Probability visualization
    - 💡 Example emails for testing
    """)

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Built with Streamlit, scikit-learn, NLTK, and pandas</p>
    </div>
""", unsafe_allow_html=True)