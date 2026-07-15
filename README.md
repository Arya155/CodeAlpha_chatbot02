# CodeAlpha_chatbot02
A chatbot that answers product FAQs by matching a user's question to the most similar pre-written FAQ using NLP preprocessing and TF-IDF + cosine similarity. Includes both a terminal version and an optional web chat UI.

Built to fulfill Task 2: FAQ Chatbot:

A collected set of FAQs (question + answer pairs) for a sample product
Text preprocessing using NLP techniques (tokenization, stopword removal, stemming)
Matching user questions to the closest FAQ using cosine similarity
Displaying the best-matching answer as a chatbot response
Optional simple chat UI for interaction
Demo
Terminal:

PulseFit FAQ Bot — ask me anything about your band. Type 'quit' to exit.

You: how much time to fully charge it
Bot: Connect the magnetic charging cable to the two pins on the back of the
     band and plug it into any USB port. A full charge takes about 90 minutes.
Web UI: chat bubbles in the browser at http://127.0.0.1:5000.

How it works
FAQ dataset (faq_data.py) — a list of (question, answer) pairs for a sample product (a fitness band). Swap this with your own product's FAQs.
Preprocessing (preprocess()) — every question, whether stored or typed by the user, goes through the same pipeline:
Lowercase
Remove punctuation
Tokenize (split into words)
Remove stopwords (common words like "is", "the", "how")
Stem each word with NLTK's PorterStemmer, so "charging", "charged", and "charge" all reduce to the same root — this lets differently-worded questions still match.
Vectorization — TfidfVectorizer (scikit-learn) turns each cleaned FAQ question into a numeric vector, weighting distinctive words more heavily than common ones.
Matching — when a user asks something, it's cleaned and vectorized the same way, then compared against every FAQ vector using cosine_similarity. The FAQ with the highest similarity score is returned as the answer.
Confidence threshold — if the best match scores below 0.25, the bot admits it doesn't know rather than returning a wrong answer.
Tech stack
Layer	Technology
NLP preprocessing	Python re, NLTK (PorterStemmer)
Similarity matching	scikit-learn (TfidfVectorizer, cosine_similarity)
CLI interface	Python input() loop
Web backend (optional)	Flask
Web frontend (optional)	HTML, CSS, vanilla JavaScript (fetch)
Project structure
.
├── faq_data.py          # FAQ knowledge base (question/answer pairs)
├── faq_matcher.py        # Preprocessing + TF-IDF + cosine similarity engine
├── chatbot_cli.py         # Terminal chatbot
├── app.py                 # Flask server (optional web version)
├── templates/
│   └── index.html         # Chat bubble UI (optional web version)
└── requirements.txt
A single-file version (faq_chatbot.py, combining data + matcher + CLI loop) is also included for quick testing without multiple files.

Getting started
1. Clone the repo
bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
2. Install dependencies
bash
pip install -r requirements.txt
3. Run it
Terminal chatbot:

bash
python3 chatbot_cli.py
Web chat UI:

bash
python3 app.py
Then open http://127.0.0.1:5000 in your browser.

Customizing for your own product
Just edit faq_data.py and replace the FAQS list with your own product's questions and answers:

python
FAQS = [
    ("Your question here?", "Your answer here."),
    ("Another question?", "Another answer."),
]
No other code needs to change.

Notes & limitations
Matching is lexical (word-based), not semantic — a question sharing no words with any FAQ (e.g. "can I swim in this" vs. "Is it waterproof?") won't match, even though the meaning is related. A future improvement would be using sentence embeddings (e.g. sentence-transformers) for semantic matching.
No NLTK corpus downloads are required — stopwords are a built-in list and PorterStemmer works algorithmically, so the whole project runs offline.
The confidence threshold (0.25) can be tuned in faq_matcher.py depending on how strict or lenient you want the matching to be.
License
MIT — feel free to use, modify, and share.

Author
Built as part of an NLP/chatbot assignment (Task 2: FAQ Chatbot using cosine similarity matching).
