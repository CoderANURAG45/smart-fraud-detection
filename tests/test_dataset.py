from transformers import AutoTokenizer
from src.preprocess import load_and_preprocess
from src.dataset import FraudDataset
from src.config import MODEL_NAME, MAX_LENGTH


def test_fraud_dataset():
    df, _ = load_and_preprocess("data/raw/fraud_data.csv")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    dataset = FraudDataset(
        texts=df["text"].tolist(),
        labels=df["label_id"].tolist(),
        tokenizer=tokenizer,
        max_length=MAX_LENGTH
    )

    sample = dataset[0]

    print("Keys:", sample.keys())
    print("Input IDs shape:", sample["input_ids"].shape)
    print("Attention mask shape:", sample["attention_mask"].shape)
    print("Label:", sample["labels"])


if __name__ == "__main__":
    test_fraud_dataset()
