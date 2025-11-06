import pandas as pd
import numpy as np


class DataLoader:
    """Load and prepare sample email data for training."""

    @staticmethod
    def get_sample_data():
        """Generate sample email data for demonstration."""

        # Sample spam emails
        spam_emails = [
            "Congratulations! You've won a $1000 gift card. Click here to claim now!",
            "URGENT: Your account will be closed. Verify your information immediately.",
            "Make money fast! Work from home and earn $5000 per week guaranteed!",
            "You have been selected for a special offer. Limited time only!",
            "Free viagra! Buy now and get 50% discount on all products.",
            "Dear friend, I am a prince from Nigeria and need your help transferring funds.",
            "Get rich quick! Investment opportunity with 500% returns guaranteed!",
            "Your PayPal account has been suspended. Click here to restore access.",
            "Hot singles in your area want to meet you! Sign up now for free!",
            "Claim your free iPhone now! You are our lucky winner today!",
            "Lose 30 pounds in 30 days with this miracle pill! Order now!",
            "Your computer has been infected! Download our antivirus immediately!",
            "Congratulations! You've been approved for a $50000 loan with no credit check!",
            "Work from home and make $10000 per month! No experience required!",
            "Your package is waiting. Pay customs fee to receive your delivery.",
        ]

        # Sample legitimate emails
        ham_emails = [
            "Hi John, can we schedule a meeting for tomorrow at 2pm to discuss the project?",
            "Thanks for your email. I've reviewed the document and have some feedback to share.",
            "Reminder: Team standup meeting is at 10am today in conference room B.",
            "Please find attached the quarterly report for your review. Let me know if you have questions.",
            "Your order #12345 has been shipped and will arrive in 3-5 business days.",
            "Thank you for your purchase. Your receipt is attached to this email.",
            "Hi Mom, I'll be home for dinner tonight around 7pm. See you then!",
            "The project deadline has been extended to next Friday. Please update your timeline.",
            "Your subscription renewal is coming up next month. No action needed at this time.",
            "Meeting notes from today's discussion are attached. Please review and provide feedback.",
            "Your flight confirmation for trip to Boston on March 15th is attached.",
            "Hi Sarah, thanks for the introduction. I'd love to connect and discuss potential collaboration.",
            "Your monthly bank statement is now available. Login to view your account details.",
            "Reminder: Your dentist appointment is scheduled for Thursday at 3pm.",
            "The conference agenda has been updated. Please check the new schedule on our website.",
        ]

        # Create DataFrame
        emails = spam_emails + ham_emails
        labels = [1] * len(spam_emails) + [0] * len(ham_emails)  # 1 = spam, 0 = ham

        df = pd.DataFrame({
            'email': emails,
            'label': labels
        })

        # Shuffle the data
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        return df

    @staticmethod
    def split_data(df, test_size=0.3, random_state=42):
        """Split data into training and testing sets."""
        from sklearn.model_selection import train_test_split

        X = df['email']
        y = df['label']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        return X_train, X_test, y_train, y_test