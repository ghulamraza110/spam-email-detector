import pickle
import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from feature_extractor import EmailFeatureExtractor
from data_loader import DataLoader


class SpamDetector:
    """Spam email detector using Naive Bayes classifier."""

    def __init__(self):
        self.model = MultinomialNB()
        self.feature_extractor = EmailFeatureExtractor(max_features=3000)
        self.is_trained = False

    def train(self, X_train, y_train):
        """Train the spam detector model."""
        # Extract features
        X_train_features = self.feature_extractor.fit_transform(X_train)

        # Train model
        self.model.fit(X_train_features, y_train)
        self.is_trained = True

        return self

    def predict(self, emails):
        """Predict whether emails are spam or not."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")

        # Handle single email
        if isinstance(emails, str):
            emails = [emails]

        # Extract features
        X_features = self.feature_extractor.transform(emails)

        # Predict
        predictions = self.model.predict(X_features)
        probabilities = self.model.predict_proba(X_features)

        return predictions, probabilities

    def evaluate(self, X_test, y_test):
        """Evaluate model performance."""
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")

        # Extract features
        X_test_features = self.feature_extractor.transform(X_test)

        # Predict
        y_pred = self.model.predict(X_test_features)

        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }

        return metrics

    def get_prediction_label(self, prediction):
        """Convert prediction to human-readable label."""
        return "SPAM" if prediction == 1 else "HAM (Legitimate)"

    @staticmethod
    def load_and_train_model():
        """Load sample data and train a new model."""
        # Load sample data
        data_loader = DataLoader()
        df = data_loader.get_sample_data()

        # Split data
        X_train, X_test, y_train, y_test = data_loader.split_data(df)

        # Create and train detector
        detector = SpamDetector()
        detector.train(X_train, y_train)

        # Evaluate
        metrics = detector.evaluate(X_test, y_test)

        return detector, metrics, (X_test, y_test)