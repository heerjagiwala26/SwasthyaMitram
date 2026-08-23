"""
Lightweight NLU engine for the public health chatbot.

In production this layer would be swapped for Rasa NLU or Dialogflow ES/CX,
as called out in the problem statement's technical feasibility section.
For this prototype we use a TF-IDF + cosine-similarity intent classifier
(scikit-learn) so the whole thing runs offline with no paid API keys,
while still demonstrating the same request/response contract a real
Rasa NLU server would expose (`{intent, confidence}`).
"""
import json
import os
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CONFIDENCE_THRESHOLD = 0.20  # below this -> fallback intent

# Unicode block ranges used for a fast, dependency-free language guess.
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
ODIA_RE = re.compile(r"[\u0B00-\u0B7F]")


def detect_language(text: str) -> str:
    """Very small heuristic language detector: script-range based.
    Falls back to English. Good enough for demo purposes; production
    would use a proper langid model or rely on the WhatsApp locale field.
    """
    if ODIA_RE.search(text):
        return "or"
    if DEVANAGARI_RE.search(text):
        return "hi"
    return "en"


class IntentClassifier:
    def __init__(self, intents_path=None):
        intents_path = intents_path or os.path.join(DATA_DIR, "intents.json")
        with open(intents_path, "r", encoding="utf-8") as f:
            self.intents = json.load(f)

        self._corpus = []
        self._labels = []
        for intent_name, payload in self.intents.items():
            for example in payload["examples"]:
                self._corpus.append(example.lower())
                self._labels.append(intent_name)

        # Word-level TF-IDF generalizes better to unseen English/Hinglish
        # phrasing than char n-grams (which over-match short/random strings).
        # sklearn's default token pattern is unicode-aware, so Hindi/Odia
        # script tokens are handled the same way as English ones.
        self.vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1)
        self._matrix = self.vectorizer.fit_transform(self._corpus)

    def classify(self, text: str):
        """Return (intent_name, confidence) for the given user utterance."""
        query_vec = self.vectorizer.transform([text.lower()])
        sims = cosine_similarity(query_vec, self._matrix)[0]
        best_idx = sims.argmax()
        best_score = float(sims[best_idx])
        best_label = self._labels[best_idx]

        if best_score < CONFIDENCE_THRESHOLD:
            return "fallback", best_score
        return best_label, best_score

    def respond(self, intent_name: str, lang: str) -> str:
        payload = self.intents.get(intent_name)
        if not payload:
            return None
        key = f"response_{lang}"
        return payload.get(key) or payload.get("response_en")


FALLBACK_RESPONSES = {
    "en": "Sorry, I did not fully understand that. You can ask me about disease symptoms (dengue, malaria, COVID, diarrhoea, TB), vaccination schedules, outbreak alerts, or prevention tips. You can also type 'emergency' for helpline numbers.",
    "hi": "\u092e\u0941\u091d\u0947 \u092f\u0939 \u0938\u092e\u091d \u0928\u0939\u0940\u0902 \u0906\u092f\u093e\u0964 \u0906\u092a \u092e\u0941\u091d\u0938\u0947 \u092c\u0940\u092e\u093e\u0930\u0940 \u0915\u0947 \u0932\u0915\u094d\u0937\u0923, \u091f\u0940\u0915\u093e\u0915\u0930\u0923 \u0938\u0942\u091a\u0940, \u092a\u094d\u0930\u0915\u094b\u092a \u0938\u0942\u091a\u0928\u093e \u092f\u093e \u092c\u091a\u093e\u0935 \u0915\u0947 \u092c\u093e\u0930\u0947 \u092e\u0947\u0902 \u092a\u0942\u091b \u0938\u0915\u0924\u0947 \u0939\u0948\u0902\u0964",
    "or": "\u0906\u092a\u0923\u0902\u0915 \u092a\u094d\u0930\u0936\u094d\u0928 \u092c\u0941\u091d\u093f\u092a\u093e\u0930\u09bf\u0932\u093f\u0964 \u09b0\u094b\u0917 \u09b2\u0915\u094d\u09b7\u09a3, \u091f\u093f\u0915\u093e \u09b8\u09c2\u091a\u09c0 \u09ac\u093e \u09aa\u094d\u09b0\u09a4\u09bf\u09b0\u094b\u09a7 \u09b8\u092e\u094d\u092a\u0930\u094d\u0915\u0947 \u09aa\u091a\u093e\u09b0\u09a8\u094d\u09a4\u09c1\u0964",
}
