import torch

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256
BATCH_SIZE = 8
EPOCHS = 8
LEARNING_RATE = 2e-5
NUM_LABELS = 4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
