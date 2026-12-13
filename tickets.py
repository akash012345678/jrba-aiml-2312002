"""Support ticket text classification with human fallback for Malligai Fibernet."""

import re
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

CATEGORIES = ["billing", "installation", "no_connection", "slow_speed"]


# Generated with Antigravity: clean_text normalizes ticket text to lowercase alphanumeric words.
def clean_text(text):
    """Lowercase text, replace non-alphanumeric chars with spaces, and squeeze spaces."""
    lowered = str(text).lower()
    alnum_only = re.sub(r"[^a-z0-9 ]", " ", lowered)
    squeezed = re.sub(r" +", " ", alnum_only)
    return squeezed.strip()


def build_text_model():
    """Return the TF-IDF + Multinomial Naive Bayes text classification pipeline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))),
        ("nb", MultinomialNB(alpha=0.1)),
    ])


# Generated with Antigravity: train_and_evaluate splits tickets 75/25 stratified and scores accuracy/macro_f1.
def train_and_evaluate(df):
    """Split ticket data 75/25 stratified, train model, and return (model, metrics, X_test, y_test)."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["category"],
        test_size=0.25,
        stratify=df["category"],
        random_state=42,
    )
    model = build_text_model()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 3),
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 3),
    }
    return model, metrics, X_test, y_test


# Generated with Antigravity: top_words extracts the n highest-probability n-grams for a category.
def top_words(model, category, n=5):
    """Return top n words/bigrams for category sorted by probability descending, then A-Z."""
    nb = model.named_steps["nb"]
    tfidf = model.named_steps["tfidf"]

    classes = list(nb.classes_)
    cat_idx = classes.index(category)
    log_probs = nb.feature_log_prob_[cat_idx]
    feature_names = tfidf.get_feature_names_out()

    ranked = sorted(zip(feature_names, log_probs), key=lambda pair: (-float(pair[1]), pair[0]))
    return [str(word) for word, _ in ranked[:n]]


# Generated with Antigravity: predict_ticket predicts category with confidence threshold fallback.
def predict_ticket(model, text, min_confidence=0.5):
    """Return (category, probability) or ('needs_human', probability) when confidence is low."""
    probs = model.predict_proba([text])[0]
    best_idx = int(probs.argmax())
    best_prob = float(probs[best_idx])
    rounded_prob = round(best_prob, 2)

    if best_prob < min_confidence:
        return "needs_human", rounded_prob

    best_category = str(model.named_steps["nb"].classes_[best_idx])
    return best_category, rounded_prob


# Generated with Antigravity: main handles CLI ticket prediction and usage errors.
def main(argv=None):
    """Train on data/tickets.csv and predict the category for the supplied ticket text."""
    args = sys.argv[1:] if argv is None else list(argv)
    if not args:
        print('Usage: python tickets.py "<ticket text>"', file=sys.stderr)
        return 1

    ticket_text = " ".join(args)
    df = pd.read_csv("data/tickets.csv")
    model = build_text_model()
    model.fit(df["text"], df["category"])

    category, probability = predict_ticket(model, ticket_text)
    if category == "needs_human":
        print(f"needs_human ({probability:.2f}) - send to a support agent")
    else:
        print(f"{category} ({probability:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
