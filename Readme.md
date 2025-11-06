# 📧 Spam Email Detector
A machine learning-based spam email detector built with Python, scikit-learn, NLTK, and pandas using Streamlit. This project uses a Naive Bayes classifier with TF-IDF vectorization to classify emails as spam or legitimate (ham).

## 🚀 Features
Machine Learning Classification: Uses Multinomial Naive Bayes algorithm  
TF-IDF Vectorization: Extracts meaningful features from email text  
Interactive Web Interface: Built with Streamlit for easy testing  
Performance Metrics: Displays accuracy, precision, recall, and F1 score  
Batch Processing: Classify multiple emails at once  
Real-time Predictions: Get instant classification results with probability scores  

## 📋 Requirements
Python 3.7+  
streamlit  
scikit-learn  
nltk  
pandas  
numpy  

## 🛠️ Installation
Install dependencies:
```
pip install -r requirements.txt
```
Run the application:
```
streamlit run app.py
```

## 📊 Dataset
The project uses sample email data inspired by:

Enron Email Dataset: Real-world email corpus  
SpamAssassin Public Dataset: Labeled spam and ham emails  
The current implementation includes sample emails for demonstration. For production use, you can integrate the full datasets.

## 🎯 How It Works
Text Preprocessing: Cleans email text by removing URLs, email addresses, special characters  
Feature Extraction: Uses TF-IDF vectorization to convert text to numerical features  
Classification: Naive Bayes classifier predicts spam vs. ham  
Evaluation: Provides detailed metrics and confusion matrix  

## 🔧 Project Structure
```
├── app.py                  # Main Streamlit application
├── spam_detector.py        # Core spam detection model
├── feature_extractor.py    # Text preprocessing and feature extraction
├── data_loader.py          # Dataset loading utilities
├── requirements.txt        # Project dependencies
└── README.md              # Project documentation
```

## 📈 Model Performance
The model achieves high accuracy on the sample dataset:

Accuracy: ~90-95%  
Precision: High spam detection precision  
Recall: Good coverage of spam emails  
F1 Score: Balanced performance metric  

## 🎨 Usage
Train Model: Click “Train Model” in the sidebar  
Test Single Email: Enter email text and click “Classify Email”  
Batch Classification: Use the batch feature to classify multiple emails  
View Metrics: Check model performance in the dashboard  

## 🔍 Example Classifications
Spam Examples:

“Congratulations! You’ve won $1,000,000!”  
“URGENT: Verify your account immediately”  
“Make money fast! Work from home!”

Ham Examples:

“Hi, can we schedule a meeting tomorrow?”  
“Your order has been shipped”  
“Thanks for your email, I’ll review the document”

## 🚀 Future Enhancements
Integration with full Enron and SpamAssassin datasets  
Support for email attachments analysis  
Advanced deep learning models (LSTM, BERT)  
Email header analysis  
Real-time email monitoring  
Custom model training with user data  

## 📝 License
This project is for educational purposes.

## 🤝 Contributing
Feel free to submit issues and enhancement requests!

## 📧 Contact
For questions or feedback, please open an issue in the repository.

