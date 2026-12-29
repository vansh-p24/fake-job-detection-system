import re
import numpy as np
import nltk
from nltk.corpus import stopwords

try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords', quiet=True)
    stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'\W', ' ', text)
    text = text.split()
    text = [word for word in text if word not in stop_words]
    return " ".join(text)


# -------------------------------
# Scam Pattern Features
# -------------------------------
# These catch red flags that TF-IDF alone misses,
# especially Indian-style and modern scam patterns.

SCAM_PHRASES = [
    r'work\s*from\s*home',
    r'no\s*(prior\s*)?experience\s*(required|needed)',
    r'freshers?\s*(can\s*apply|welcome|encouraged)',
    r'guaranteed\s*(weekly|daily|monthly)?\s*pay',
    r'immediate\s*(hiring|start|joining)',
    r'urgently\s*hiring',
    r'earn\s*(up\s*to|from|money)',
    r'telegram|whatsapp',
    r'no\s*fixed\s*(working\s*)?hours',
    r'work\s*from\s*anywhere',
    r'performance[\s\-]*based\s*bonus',
    r'weekly\s*pay(ment|out)?s?',
    r'training\s*will\s*be\s*(given|provided)',
    r'must\s*have\s*a?\s*laptop',
    r'start\s*immediately',
    r'simple\s*(data|task|work)',
    r'high\s*earning\s*potential',
    r'no\s*interview',
    r'limited\s*(seats?|positions?|slots?)',
    r'join\s*(our\s*)?(telegram|whatsapp)',
    r'send\s*(your\s*)?(resume|cv)\s*(to|on|via)\s*(whatsapp|telegram|email)',
    r'contact\s*(hr|us)\s*(on|via)\s*(whatsapp|telegram)',
    r'pay\s*(registration|fee|advance)',
    r'100%\s*(remote|guaranteed)',
    r'data\s*entry\s*(operator|clerk|job)',
]

def extract_scam_features(text):
    """
    Returns a numpy array of binary features (0 or 1)
    indicating which scam patterns were found in the text.
    """
    text_lower = str(text).lower()
    features = []
    for pattern in SCAM_PHRASES:
        features.append(1 if re.search(pattern, text_lower) else 0)
    return np.array(features)

def get_scam_feature_names():
    """Returns readable names for each scam pattern feature."""
    names = []
    for i, pattern in enumerate(SCAM_PHRASES):
        # Clean up regex for display
        name = f"scam_pattern_{i}"
        names.append(name)
    return names