import pandas as pd
from sklearn.preprocessing import LabelEncoder
import re


def clean_text(text: str) -> str:
    """
    Basic text cleaning for email/document text.
    """
    text = text.lower()
    text = re.sub(r"http\S+", "", text)     # remove URLs
    text = re.sub(r"[^a-zA-Z\s]", "", text) # remove special chars
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_and_preprocess(csv_path: str):
    """
    Load CSV, clean text, encode labels.
    """
    df = pd.read_csv(csv_path)

    df["text"] = df["text"].apply(clean_text)

    label_encoder = LabelEncoder()
    df["label_id"] = label_encoder.fit_transform(df["label"])

    return df, label_encoder
