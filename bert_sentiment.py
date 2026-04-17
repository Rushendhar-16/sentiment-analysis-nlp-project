# ==========================================
# BERT SENTIMENT ANALYSIS (PYTORCH FIXED)
# ==========================================

from transformers import pipeline
import torch

# Force PyTorch (prevents Keras error)
device = 0 if torch.cuda.is_available() else -1

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment",
    framework="pt",   # 🔥 FORCE PYTORCH
    device=device
)

print("✅ BERT Model Loaded (PyTorch)")

# ==========================================
# ADVANCED SENTIMENT FUNCTION
# ==========================================

def predict_sentiment(text):
    try:
        result = sentiment_pipeline(text[:512])[0]  # limit length

        label = result['label']   # e.g., '1 star'
        score = result['score']

        stars = int(label[0])

        # ===============================
        # FINAL CLASSIFICATION LOGIC
        # ===============================

        if stars >= 4:
            return f"Positive 😊 (Confidence: {score:.2f})"
        
        elif stars == 3:
            return f"Neutral 😐 (Confidence: {score:.2f})"
        
        elif stars == 2:
            return f"Mixed 😐 (Confidence: {score:.2f})"
        
        else:
            return f"Negative 😡 (Confidence: {score:.2f})"

    except Exception as e:
        return f"Error: {str(e)}"