
import time
import joblib
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from datasets import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# GET PROJECT DIRECTORIES

base_path = Path(__file__).resolve().parent.parent
data_path = base_path / "data"
model_path = base_path / "models"

model_path.mkdir(parents=True, exist_ok=True)


# LOAD DATASETS

train_df = pd.read_csv(data_path / "train.csv")
val_df = pd.read_csv(data_path / "validation.csv")
test_df = pd.read_csv(data_path / "test.csv")


# LOAD PRETRAINED TOKENIZER

MODEL_NAME = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# PREPARE DATASET

def prepare_dataset(train, validation, test, target):

    labels = sorted(train[target].unique())

    label2id = {
        label: i for i, label in enumerate(labels)
    }

    id2label = {
        i: label for label, i in label2id.items()
    }

    train_data = train[["text", target]].copy()
    val_data = validation[["text", target]].copy()
    test_data = test[["text", target]].copy()

    for frame in [train_data, val_data, test_data]:

        frame["labels"] = frame[target].map(label2id)

        if frame["labels"].isna().any():
            raise ValueError(
                f"Unknown label found in {target} dataset"
            )

    train_dataset = Dataset.from_pandas(
        train_data[["text", "labels"]]
    )

    val_dataset = Dataset.from_pandas(
        val_data[["text", "labels"]]
    )

    test_dataset = Dataset.from_pandas(
        test_data[["text", "labels"]]
    )

    def tokenize(batch):

        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=128
        )

    train_dataset = train_dataset.map(
        tokenize,
        batched=True
    )

    val_dataset = val_dataset.map(
        tokenize,
        batched=True
    )

    test_dataset = test_dataset.map(
        tokenize,
        batched=True
    )

    columns = [
        "input_ids",
        "attention_mask",
        "labels"
    ]

    train_dataset.set_format(
        "torch",
        columns=columns
    )

    val_dataset.set_format(
        "torch",
        columns=columns
    )

    test_dataset.set_format(
        "torch",
        columns=columns
    )

    return (
        train_dataset,
        val_dataset,
        test_dataset,
        labels,
        id2label
    )


# EVALUATION METRICS

def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(
        logits,
        axis=-1
    )

    return {
        "accuracy": accuracy_score(
            labels,
            predictions
        ),

        "macro_f1": f1_score(
            labels,
            predictions,
            average="macro",
            zero_division=0
        )
    }


# TRAIN DISTILBERT MODEL

def train_model(target):

    print(
        f"\nTRAINING DISTILBERT FOR {target.upper()}"
    )

    (
        train_dataset,
        val_dataset,
        test_dataset,
        labels,
        id2label
    ) = prepare_dataset(
        train_df,
        val_df,
        test_df,
        target
    )

    # LOAD DISTILBERT MODEL

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(labels),
        id2label=id2label,
        label2id={
            v: k for k, v in id2label.items()
        }
    )

    output_dir = model_path / f"distilbert_{target}"

    # TRAINING CONFIGURATION

    training_args = TrainingArguments(
        output_dir=str(output_dir),

        num_train_epochs=3,

        per_device_train_batch_size=8,

        per_device_eval_batch_size=8,

        learning_rate=2e-5,

        weight_decay=0.01,

        eval_strategy="epoch",

        save_strategy="epoch",

        load_best_model_at_end=True,

        metric_for_best_model="macro_f1",

        greater_is_better=True,

        logging_steps=10,

        report_to="none",

        seed=42,

        use_cpu=not torch.cuda.is_available()
    )

    # CREATE TRAINER

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics
    )

    # TRAIN MODEL

    start_time = time.perf_counter()

    trainer.train()

    training_time = (
        time.perf_counter() - start_time
    )

    # EVALUATE MODEL

    val_metrics = trainer.evaluate(
        val_dataset
    )

    test_metrics = trainer.evaluate(
        test_dataset
    )

    print("\nVALIDATION RESULTS")
    print(val_metrics)

    print("\nTEST RESULTS")
    print(test_metrics)

    # PRIORITY CLASSIFICATION REPORT

    if target == "priority":

        priority_result = trainer.predict(
            test_dataset
        )

        predictions = np.argmax(
            priority_result.predictions,
            axis=1
        )

        actual = priority_result.label_ids

        print("\nPRIORITY CLASSIFICATION REPORT")

        print(
            classification_report(
                actual,
                predictions,
                labels=list(range(len(labels))),
                target_names=[
                    id2label[i]
                    for i in range(len(labels))
                ],
                zero_division=0
            )
        )

        print("\nPRIORITY CONFUSION MATRIX")

        print(
            confusion_matrix(
                actual,
                predictions,
                labels=list(range(len(labels)))
            )
        )

    # MEASURE INFERENCE TIME

    sample = test_dataset.select(
        range(min(10, len(test_dataset)))
    )

    start_time = time.perf_counter()

    trainer.predict(sample)

    inference_time = (
        time.perf_counter() - start_time
    ) / len(sample)

    # SAVE MODEL AND TOKENIZER

    trainer.save_model(
        str(output_dir)
    )

    tokenizer.save_pretrained(
        str(output_dir)
    )

    return {
        "target": target,

        "validation_accuracy":
            val_metrics["eval_accuracy"],

        "validation_macro_f1":
            val_metrics["eval_macro_f1"],

        "test_accuracy":
            test_metrics["eval_accuracy"],

        "test_macro_f1":
            test_metrics["eval_macro_f1"],

        "training_time":
            training_time,

        "inference_time":
            inference_time
    }


# TRAIN CATEGORY AND PRIORITY MODELS

results = []

for target in ["category", "priority"]:

    results.append(
        train_model(target)
    )


# SAVE DISTILBERT RESULTS

distilbert_results = pd.DataFrame(
    results
)

print("\nDISTILBERT RESULTS")

print(
    distilbert_results.to_string(
        index=False
    )
)

distilbert_results.to_csv(
    data_path / "distilbert_results.csv",
    index=False
)


# COMPARE TF-IDF AND DISTILBERT

comparison = []

for target in ["category", "priority"]:

    baseline_model = joblib.load(
        model_path / f"{target}_model.joblib"
    )

    X_test = (
        test_df["text"]
        .fillna("")
        .astype(str)
    )

    y_test = test_df[target]

    # TF-IDF INFERENCE TIME

    start_time = time.perf_counter()

    baseline_predictions = baseline_model.predict(
        X_test
    )

    baseline_inference_time = (
        time.perf_counter() - start_time
    ) / len(X_test)

    comparison.append({

        "Task": target,

        "Model": "TF-IDF + Logistic Regression",

        "Accuracy": accuracy_score(
            y_test,
            baseline_predictions
        ),

        "Macro F1": f1_score(
            y_test,
            baseline_predictions,
            average="macro"
        ),

        "Training Time (seconds)": "Not recorded in Part 1",

        "Inference Time (seconds/ticket)":
            baseline_inference_time
    })

    result = next(
        r for r in results
        if r["target"] == target
    )

    comparison.append({

        "Task": target,

        "Model": "DistilBERT",

        "Accuracy": result["test_accuracy"],

        "Macro F1": result["test_macro_f1"],

        "Training Time (seconds)":
            result["training_time"],

        "Inference Time (seconds/ticket)":
            result["inference_time"]
    })


# SAVE FINAL COMPARISON

comparison_df = pd.DataFrame(
    comparison
)

comparison_df.to_csv(
    data_path / "model_comparison.csv",
    index=False
)

print("\nFINAL MODEL COMPARISON")

print(
    comparison_df.to_string(
        index=False
    )
)

print("\nALL TASKS COMPLETED SUCCESSFULLY!")
