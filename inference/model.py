import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from src.config import DEVICE, MAX_LENGTH

MODEL_PATH = "models/fraud_classifier"

# Load once (important for performance)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(DEVICE)
model.eval()

LABEL_MAP = {
    0: "impersonation",
    1: "invoice_fraud",
    2: "normal",
    3: "phishing"
}


def predict(text: str):
    encoding = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(DEVICE)
    attention_mask = encoding["attention_mask"].to(DEVICE)

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

    probs = torch.softmax(outputs.logits, dim=1)
    confidence, predicted_class = torch.max(probs, dim=1)

    return {
        "prediction": LABEL_MAP[predicted_class.item()],
        "confidence": round(confidence.item(), 4)
    }
