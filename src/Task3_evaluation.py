
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline
)
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    f1_score
)

# SET PROJECT PATHS
base_path = Path(__file__).resolve().parent.parent
data_path = base_path / "data"
model_path = base_path / "models"

# LOAD TEST DATA
test_df = pd.read_csv(data_path / "test.csv")

device = 0 if torch.cuda.is_available() else -1

# LOAD AND EVALUATE SAVED MODELS
def evaluate_model(target):

    print(f"\n{'=' * 50}")
    print(f"{target.upper()} MODEL EVALUATION")
    print(f"{'=' * 50}")

    saved_path = model_path / f"distilbert_{target}"

    tokenizer = AutoTokenizer.from_pretrained(saved_path)

    model = AutoModelForSequenceClassification.from_pretrained(
        saved_path
    )

    classifier = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=device
    )

    texts = test_df["text"].fillna("").astype(str).tolist()
    actual = test_df[target].tolist()

    predictions = classifier(
        texts,
        batch_size=8,
        truncation=True
    )

    predicted = [
        item["label"] for item in predictions
    ]

    labels = sorted(set(actual))

    print("\nCONFUSION MATRIX")
    print(confusion_matrix(actual, predicted, labels=labels))

    print("\nCLASSIFICATION REPORT")
    print(
        classification_report(
            actual,
            predicted,
            labels=labels,
            zero_division=0
        )
    )

    print("\nTEST METRICS")
    print("Accuracy:", accuracy_score(actual, predicted))
    print(
        "Macro F1:",
        f1_score(actual, predicted, average="macro")
    )

    return classifier


# EVALUATE CATEGORY AND PRIORITY
category_model = evaluate_model("category")
priority_model = evaluate_model("priority")


# TEST FIVE NEW TICKETS
new_tickets = [
    "I was charged twice for my subscription.",
    "My delivery has not arrived yet.",
    "I cannot reset my account password.",
    "The application crashes whenever I upload a file.",
    "I want to cancel my subscription."
]

print("\n" + "=" * 50)
print("FIVE NEW TICKET PREDICTIONS")
print("=" * 50)

category_predictions = category_model(
    new_tickets,
    batch_size=8,
    truncation=True
)

priority_predictions = priority_model(
    new_tickets,
    batch_size=8,
    truncation=True
)

for i, ticket in enumerate(new_tickets):

    category = category_predictions[i]
    priority = priority_predictions[i]

    print(f"\nTicket {i + 1}: {ticket}")

    print(
        f"Category: {category['label']} "
        f"(Confidence: {category['score']:.4f})"
    )

    print(
        f"Priority: {priority['label']} "
        f"(Confidence: {priority['score']:.4f})"
    )
