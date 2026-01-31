import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AdamW
from tqdm import tqdm

from src.preprocess import load_and_preprocess
from src.dataset import FraudDataset
from src.config import (
    MODEL_NAME,
    MAX_LENGTH,
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    DEVICE,
    NUM_LABELS,
)


def train():
    # Load & preprocess data
    df, _ = load_and_preprocess("data/raw/fraud_data.csv")

    # Tokenizer & Dataset
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    dataset = FraudDataset(
        texts=df["text"].tolist(),
        labels=df["label_id"].tolist(),
        tokenizer=tokenizer,
        max_length=MAX_LENGTH
    )

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # Model
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS
    )
    model.to(DEVICE)

    # Optimizer
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0

        loop = tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for batch in loop:
            optimizer.zero_grad()

            input_ids = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels = batch["labels"].to(DEVICE)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} completed | Avg Loss: {avg_loss:.4f}")

    model.save_pretrained("models/fraud_classifier")
    tokenizer.save_pretrained("models/fraud_classifier")
    print("Model and tokenizer saved successfully.")    


if __name__ == "__main__":
    train()
