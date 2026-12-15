"""Tests for sms_spam_classifier."""

from pathlib import Path
import tempfile
import unittest

from sms_spam_classifier import load_dataset, predict_message, train_and_evaluate


SAMPLE_CSV = """v1,v2,,,
ham,"Ok lar... Joking wif u oni...",,,
ham,"I'm gonna be home soon and i don't want to talk about this stuff anymore tonight, k?",,,
ham,"Fine if that's the way u feel. That's the way its gota b",,,
ham,"Is that seriously how you spell his name?",,,
ham,"Just forced myself to eat a slice. I'm really not hungry tho.",,,
ham,"Have a good evening and see you tomorrow morning.",,,
ham,"Nah I don't think he goes to usf, he lives around here though",,,
ham,"Sorry, I'll call later in meeting.",,,
spam,"Free entry in 2 a wkly comp to win FA Cup final tkts! Text FA to 87121",,,
spam,"URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot!",,,
spam,"Congratulations! You won a free prize. Claim now!",,,
spam,"WINNER!! As a valued network customer you have been selected to receivea £900 prize reward!",,,
"""


class TestSmsSpamClassifier(unittest.TestCase):
    def test_load_train_and_predict(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "spam.csv"
            csv_path.write_text(SAMPLE_CSV, encoding="latin-1")

            df = load_dataset(csv_path)
            self.assertEqual(list(df.columns), ["label", "message"])
            self.assertEqual(set(df["label"].unique()), {0, 1})

            vectorizer, model = train_and_evaluate(df, test_size=0.25, random_state=42)
            pred_spam = predict_message(
                vectorizer, model, "Congratulations! You won a free prize. Claim now!"
            )
            self.assertEqual(pred_spam, "Spam Message")


if __name__ == "__main__":
    unittest.main()
