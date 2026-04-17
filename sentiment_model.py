# ==========================================
# INDUSTRY LEVEL SENTIMENT ANALYSIS SYSTEM
# ==========================================

import pandas as pd
import re
import nltk
import emoji
from langdetect import detect

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

nltk.download('stopwords')

# ==========================================
# LOAD DATA
# ==========================================

url = "https://raw.githubusercontent.com/dD2405/Twitter_Sentiment_Analysis/master/train.csv"
df = pd.read_csv(url)

df = df[['label', 'tweet']]
df.columns = ['sentiment', 'review']

# ==========================================
# PREPROCESSING
# ==========================================

ps = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = re.sub('[^a-zA-Z]', ' ', str(text))
    text = text.lower()
    words = text.split()
    words = [ps.stem(w) for w in words if w not in stop_words]
    return ' '.join(words)

df['clean'] = df['review'].apply(preprocess)

# ==========================================
# TRAIN MODEL
# ==========================================

tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(df['clean'])
y = df['sentiment']

model = LinearSVC()
model.fit(X, y)

print("✅ Model Ready")

# ==========================================
# ADVANCED DETECTION LOGIC
# ==========================================

positive_words = ["good","great","excellent","amazing","love","best","awesome","perfect","worth","recommended"]
negative_words = ["bad","worst","poor","waste","terrible","hate","slow","bug","issue","refund"]

hinglish_positive = ["accha","mast","badiya","sahi","achha"]
hinglish_negative = ["bekar","bakwas","faltu","ghatiya"]

sarcasm_phrases = ["oh great","just what i needed","yeah right","thanks a lot"]

spam_patterns = ["buy now","click here","free offer","visit link"]

def detect_emoji_sentiment(text):
    emojis = emoji.emoji_list(text)
    pos_emojis = ["😊","😍","❤️","🔥"]
    neg_emojis = ["😡","😞","💔","😠"]

    score = 0
    for e in emojis:
        if e['emoji'] in pos_emojis:
            score += 1
        elif e['emoji'] in neg_emojis:
            score -= 1
    return score

# ==========================================
# MAIN FUNCTION
# ==========================================

def predict_sentiment(text):
    text_lower = text.lower()

    # ==========================
    # 1. SPAM DETECTION
    # ==========================
    for s in spam_patterns:
        if s in text_lower:
            return "Spam ⚠️"

    # ==========================
    # 2. SHORT REVIEW
    # ==========================
    if len(text.split()) <= 2:
        if "good" in text_lower:
            return "Positive 😊 (Short)"
        elif "bad" in text_lower:
            return "Negative 😡 (Short)"
        else:
            return "Neutral 😐 (Short)"

    # ==========================
    # 3. SARCASM
    # ==========================
    for s in sarcasm_phrases:
        if s in text_lower:
            return "Negative 😡 (Sarcasm)"

    # ==========================
    # 4. EMOJI ANALYSIS
    # ==========================
    emoji_score = detect_emoji_sentiment(text)

    # ==========================
    # 5. KEYWORD ANALYSIS
    # ==========================
    pos = sum([1 for w in positive_words if w in text_lower])
    neg = sum([1 for w in negative_words if w in text_lower])

    pos += sum([1 for w in hinglish_positive if w in text_lower])
    neg += sum([1 for w in hinglish_negative if w in text_lower])

    pos += max(0, emoji_score)
    neg += abs(min(0, emoji_score))

    # ==========================
    # 6. MIXED SENTIMENT 🔥
    # ==========================
    if pos > 0 and neg > 0:
        return "Mixed 😐 (Positive + Negative)"

    # ==========================
    # 7. RULE BASED
    # ==========================
    if pos > neg:
        return "Positive 😊"
    elif neg > pos:
        return "Negative 😡"

    # ==========================
    # 8. ML FALLBACK
    # ==========================
    cleaned = preprocess(text)
    vec = tfidf.transform([cleaned])
    pred = model.predict(vec)[0]

    if pred == 1:
        return "Positive 😊"
    else:
        return "Negative 😡"