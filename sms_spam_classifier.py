"""SMS Spam Collection classifier using TF-IDF and Multinomial Naive Bayes."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

DATASET_HANDLE = "uciml/sms-spam-collection-dataset"
DEFAULT_SAMPLE_MESSAGE = "Congratulations! You won a free prize. Claim now!"


def load_dataset(csv_path: Path | None = None) -> pd.DataFrame:
    """Download (if needed) and load the SMS Spam Collection dataset."""
    if csv_path is None:
        import kagglehub

        dataset_dir = Path(kagglehub.dataset_download(DATASET_HANDLE))
        print("Path to dataset files:", dataset_dir)
        csv_path = dataset_dir / "spam.csv"

    df = pd.read_csv(csv_path, encoding="latin-1")
    df = df[["v1", "v2"]].copy()
    df.columns = ["label", "message"]
    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    return df


def train_and_evaluate(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
    max_features: int = 5000,
) -> tuple[TfidfVectorizer, MultinomialNB]:
    """Train a TF-IDF + MultinomialNB classifier and print evaluation metrics."""
    X = df["message"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    vectorizer = TfidfVectorizer(stop_words="english", max_features=max_features)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_tfidf, y_train)

    y_pred = model.predict(X_test_tfidf)

    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["ham", "spam"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    return vectorizer, model


def predict_message(
    vectorizer: TfidfVectorizer, model: MultinomialNB, message: str
) -> str:
    """Classify a single SMS message as Spam or Not Spam (Ham)."""
    message_tfidf = vectorizer.transform([message])
    prediction = model.predict(message_tfidf)[0]
    return "Spam Message" if prediction == 1 else "Not Spam (Ham)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SMS Spam Classifier")
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional local path to spam.csv (skips Kaggle download when provided).",
    )
    parser.add_argument(
        "--message",
        type=str,
        default=DEFAULT_SAMPLE_MESSAGE,
        help="SMS message text to classify after training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_dataset(args.csv)
    vectorizer, model = train_and_evaluate(df)

    result = predict_message(vectorizer, model, args.message)
    print(f'\nSample message: "{args.message}"')
    print(f"Prediction: {result}")


if __name__ == "__main__":
    main()
