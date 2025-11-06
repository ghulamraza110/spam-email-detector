import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer

# Download required NLTK data
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)


class EmailFeatureExtractor:
    """Extract features from email text using TF-IDF vectorization."""

    def __init__(self, max_features=3000):
        self.max_features = max_features
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words='english',
            lowercase=True,
            ngram_range=(1, 2)
        )
        self.stemmer = PorterStemmer()

    def preprocess_text(self, text):
        """Clean and preprocess email text."""
        if not isinstance(text, str):
            return ""

        # Convert to lowercase
        text = text.lower()

        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)

        # Remove URLs
        text = re.sub(r'http\S+|www\S+', '', text)

        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)

        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        return text

    def fit_transform(self, texts):
        """Fit vectorizer and transform texts to features."""
        cleaned_texts = [self.preprocess_text(text) for text in texts]
        return self.vectorizer.fit_transform(cleaned_texts)

    def transform(self, texts):
        """Transform texts to features using fitted vectorizer."""
        cleaned_texts = [self.preprocess_text(text) for text in texts]
        return self.vectorizer.transform(cleaned_texts)