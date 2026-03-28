import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
import numpy as np

from src.preprocess import load_and_preprocess
from src.dataset import FraudDataset
from src.config import MODEL_NAME, MAX_LENGTH, BATCH_SIZE, DEVICE, NUM_LABELS

MODEL_PATH = "models/fraud_classifier"

LABEL_MAP = {
    0: "impersonation",
    1: "invoice_fraud",
    2: "normal",
    3: "phishing",
}


def evaluate(csv_path: str = "data/processed/test_data.csv"):
    """
    Load the saved model and evaluate it on the dataset.
    Prints accuracy, F1 score, per-class report, and confusion matrix.
    """
    df, label_encoder = load_and_preprocess(csv_path)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.to(DEVICE)
    model.eval()

    dataset = FraudDataset(
        texts=df["text"].tolist(),
        labels=df["label_id"].tolist(),
        tokenizer=tokenizer,
        max_length=MAX_LENGTH,
    )

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Metrics
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")
    target_names = [LABEL_MAP[i] for i in range(NUM_LABELS)]

    print(f"\n{'='*40}")
    print(f"  Evaluation Results")
    print(f"{'='*40}")
    print(f"  Accuracy : {accuracy:.4f}")
    print(f"  F1 Score : {f1:.4f} (weighted)")
    print(f"{'='*40}\n")
    print("Per-Class Report:")
    print(classification_report(all_labels, all_preds, target_names=target_names))
    print("Confusion Matrix:")
    cm = confusion_matrix(all_labels, all_preds)
    print(cm)

    return {
        "accuracy": accuracy,
        "f1_score": f1,
        "classification_report": classification_report(
            all_labels, all_preds, target_names=target_names, output_dict=True
        ),
        "confusion_matrix": cm.tolist(),
    }


if __name__ == "__main__":
    evaluate()