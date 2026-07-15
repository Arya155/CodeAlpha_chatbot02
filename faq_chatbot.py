# faq_chatbot.py
# A single-file FAQ chatbot using NLP preprocessing + TF-IDF + cosine similarity.
# Run with: python faq_chatbot.py

import re
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# 1. FAQ DATA — swap this list with your own product's questions & answers
# ---------------------------------------------------------------------------
FAQS = [
    ("How do I charge the PulseFit band?",
     "Connect the magnetic charging cable to the two pins on the back of the band and plug it into any USB port. A full charge takes about 90 minutes."),

    ("How long does the battery last?",
     "On a full charge, the PulseFit band lasts up to 7 days with typical use, including heart-rate tracking and notifications."),

    ("Is the PulseFit band waterproof?",
     "Yes, the band is rated 5ATM, meaning it can be worn while swimming or showering, but it is not recommended for hot showers or saunas."),

    ("How do I pair the band with my phone?",
     "Open the PulseFit app, tap 'Add Device', and hold your band close to your phone. Follow the on-screen Bluetooth pairing instructions."),

    ("Which phones are compatible with the app?",
     "The PulseFit app supports Android 8.0+ and iOS 13+. Both phones need Bluetooth 4.0 or later."),

    ("How accurate is the heart rate sensor?",
     "The optical heart rate sensor is accurate within about 2-3 BPM during normal activity, though intense exercise can reduce accuracy slightly."),

    ("Can I reply to messages from the band?",
     "You can view incoming messages and calls on the band, but replying is limited to quick preset responses on Android; iOS only allows viewing."),

    ("How do I reset the band to factory settings?",
     "Go to Settings > About > Factory Reset on the band, or unpair the device from the app and select 'Erase all data'."),

    ("What should I do if the band won't turn on?",
     "Charge the band for at least 30 minutes using the original cable, then hold the side button for 10 seconds to force a restart."),

    ("Does the band track sleep?",
     "Yes, it automatically tracks sleep stages, including light, deep, and REM sleep, once worn continuously overnight."),

    ("How do I update the firmware?",
     "Open the PulseFit app, go to Device Settings, and tap 'Check for Updates'. Keep the band within 2 meters of your phone during the update."),

    ("What is the warranty period?",
     "The PulseFit band comes with a 12-month limited warranty covering manufacturing defects, starting from the date of purchase."),

    ("Can I use the band without a smartphone?",
     "Yes, basic features like step counting, heart rate, and time display work standalone, but notifications and syncing require the app."),

    ("How do I change the watch face?",
     "In the PulseFit app, go to 'Watch Faces', choose a design, and tap 'Apply' to sync it to your band."),

    ("Is there a subscription fee for using the app?",
     "No, the PulseFit app and all core tracking features are free to use with no subscription required."),
]

# ---------------------------------------------------------------------------
# 2. TEXT PREPROCESSING (NLP step)
# ---------------------------------------------------------------------------
stemmer = PorterStemmer()

# Built-in stopword list so this runs fully offline (no nltk.download() needed)
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "doing", "have", "has", "had", "having",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her",
    "us", "them", "my", "your", "his", "its", "our", "their",
    "to", "of", "in", "on", "at", "for", "with", "about", "against",
    "between", "into", "through", "during", "before", "after", "above",
    "below", "from", "up", "down", "out", "off", "over", "under",
    "again", "further", "then", "once", "here", "there", "when",
    "where", "why", "how", "all", "any", "both", "each", "few",
    "more", "most", "other", "some", "such", "no", "nor", "not",
    "only", "own", "same", "so", "than", "too", "very", "can",
    "will", "just", "should", "now", "and", "or", "but", "if",
    "this", "that", "these", "those", "what", "which", "who", "whom",
}


def preprocess(text: str) -> str:
    """
    Cleans and normalizes text:
    lowercase -> remove punctuation -> tokenize -> remove stopwords -> stem
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    tokens = [stemmer.stem(t) for t in tokens]
    return " ".join(tokens)


# ---------------------------------------------------------------------------
# 3. FAQ MATCHER (TF-IDF + cosine similarity)
# ---------------------------------------------------------------------------
class FAQMatcher:
    def __init__(self, faqs, threshold: float = 0.25):
        self.threshold = threshold
        self.questions = [q for q, a in faqs]
        self.answers = [a for q, a in faqs]

        cleaned_questions = [preprocess(q) for q in self.questions]

        self.vectorizer = TfidfVectorizer()
        self.faq_matrix = self.vectorizer.fit_transform(cleaned_questions)

    def get_best_match(self, user_question: str):
        cleaned = preprocess(user_question)
        if not cleaned.strip():
            return None, None, 0.0

        user_vec = self.vectorizer.transform([cleaned])
        sims = cosine_similarity(user_vec, self.faq_matrix)[0]

        best_idx = sims.argmax()
        best_score = float(sims[best_idx])

        if best_score < self.threshold:
            return None, None, best_score

        return self.answers[best_idx], self.questions[best_idx], best_score


# ---------------------------------------------------------------------------
# 4. CHAT LOOP (runs in the terminal)
# ---------------------------------------------------------------------------
FALLBACK = "I'm not sure about that one. Could you rephrase, or ask something else about PulseFit?"


def main():
    matcher = FAQMatcher(FAQS, threshold=0.25)
    print("PulseFit FAQ Bot — ask me anything about your band. Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"quit", "exit", "bye"}:
            print("Bot: Goodbye!")
            break

        answer, matched_q, score = matcher.get_best_match(user_input)
        if answer:
            print(f"Bot: {answer}")
        else:
            print(f"Bot: {FALLBACK}")


if __name__ == "__main__":
    main()