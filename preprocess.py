"""Text preprocessing helpers for the spam detection project.

The functions in this file are intentionally simple and beginner-friendly:
lowercase text, remove punctuation, remove stopwords, tokenize, and stem words.
"""

import string

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import wordpunct_tokenize


FALLBACK_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "he",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "that",
    "the",
    "to",
    "was",
    "were",
    "will",
    "with",
    "you",
    "your",
}


stemmer = PorterStemmer()


def _load_stopwords():
    """Load NLTK stopwords, with a small offline fallback."""
    try:
        return set(stopwords.words("english"))
    except LookupError:
        return FALLBACK_STOPWORDS


STOPWORDS = _load_stopwords()
PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)


def preprocess_text(text):
    """Clean and normalize one text message.

    Steps:
    1. Convert to lowercase
    2. Remove punctuation
    3. Tokenize into words
    4. Remove stopwords and very short tokens
    5. Apply stemming
    """
    if text is None:
        return ""

    text = str(text).lower()
    text = text.translate(PUNCTUATION_TABLE)
    tokens = wordpunct_tokenize(text)

    cleaned_tokens = []
    for token in tokens:
        if token.isalpha() and token not in STOPWORDS and len(token) > 1:
            cleaned_tokens.append(stemmer.stem(token))

    return " ".join(cleaned_tokens)


def find_suspicious_words(text):
    """Find common spam-related words inside the original message."""
    spam_keywords = {
        "free",
        "winner",
        "win",
        "cash",
        "prize",
        "offer",
        "click",
        "urgent",
        "claim",
        "call",
        "text",
        "txt",
        "credit",
        "loan",
        "reward",
        "bonus",
        "limited",
        "guaranteed",
        "selected",
        "congratulations",
    }

    tokens = wordpunct_tokenize(str(text).lower())
    found_words = sorted({token for token in tokens if token in spam_keywords})
    return found_words
