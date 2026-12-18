
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import time

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# PROJECT PATHS
base_path = Path(__file__).resolve().parent.parent
data_path = base_path / "data"
model_path = base_path / "models"
model_path.mkdir(parents=True, exist_ok=True)

# LOAD DATASETS
train_df = pd.read_csv(data_path / "train.csv")
val_df = pd.read_csv(data_path / "validation.csv")

X_train = train_df["text"].fillna("").astype(str)
X_val = val_df["text"].fillna("").astype(str)

y_train_category = train_df["category"]
y_val_category = val_df["category"]

y_train_priority = train_df["priority"]
y_val_priority = val_df["priority"]

print("\nDATASET INFORMATION")
print("Training tickets:", len(train_df))
print("Validation tickets:", len(val_df))

# CREATE TF-IDF PIPELINE
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])

# HYPERPARAMETER GRID
param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "classifier__C": [0.1, 1, 10]
}

# CROSS VALIDATION
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# STORE RESULTS
results = []

# TRAIN AND EVALUATE FUNCTION
def train_and_evaluate(target_name, y_train, y_val, cmap):

    print(f"\n{'=' * 50}")
    print(f"{target_name.upper()} MODEL TRAINING")
    print(f"{'=' * 50}")

    search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
        verbose=1
    )

    start_time = time.time()

    search.fit(X_train, y_train)

    training_time = time.time() - start_time

    model = search.best_estimator_

    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)

    accuracy = accuracy_score(y_val, predictions)

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro"
    )

    inference_start = time.time()

    model.predict(X_val)

    inference_time = (
        time.time() - inference_start
    ) / len(X_val)

    print("\nBEST PARAMETERS")
    print(search.best_params_)

    print("\nMODEL RESULTS")
    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Training time:", round(training_time, 2), "seconds")
    print("Inference time per ticket:", round(inference_time, 6), "seconds")

    # CONFUSION MATRIX
    cm = confusion_matrix(
        y_val,
        predictions,
        labels=model.classes_
    )

    print("\nCONFUSION MATRIX")
    print(cm)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=model.classes_
    )

    display.plot(cmap=cmap, xticks_rotation=45)

    plt.title(f"{target_name} Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        data_path / f"{target_name.lower()}_confusion_matrix.png"
    )

    plt.show()
    plt.close()

    # ERROR ANALYSIS
    errors = []

    for i in range(len(X_val)):

        if y_val.iloc[i] != predictions[i]:

            errors.append({
                "text": X_val.iloc[i],
                "actual": y_val.iloc[i],
                "predicted": predictions[i],
                "confidence": round(
                    float(max(probabilities[i])),
                    4
                ),
                "reason": (
                    "The ticket wording may be similar to examples "
                    "from another class, or may lack sufficient "
                    "context to distinguish the correct label."
                )
            })

    error_df = pd.DataFrame(errors)

    if not error_df.empty:

        error_df = error_df.sort_values(
            "confidence"
        ).head(10)

        print("\nTOP 10 CONFUSING TICKETS")

        print(
            error_df.to_string(index=False)
        )

        error_df.to_csv(
            data_path / f"{target_name.lower()}_confusing_tickets.csv",
            index=False
        )

    else:
        print("\nNo misclassified validation tickets found.")

    # SAVE MODEL
    joblib.dump(
        model,
        model_path / f"{target_name.lower()}_model.joblib"
    )

    print("\nMODEL SAVED SUCCESSFULLY")

    # SAVE METRICS
    results.append({
        "Model": f"TF-IDF + Logistic Regression ({target_name})",
        "Accuracy": round(accuracy, 4),
        "Macro F1": round(macro_f1, 4),
        "Training Time": round(training_time, 2),
        "Inference Time Per Ticket": round(inference_time, 6),
        "Best Parameters": str(search.best_params_)
    })


# TRAIN CATEGORY MODEL
train_and_evaluate(
    "Category",
    y_train_category,
    y_val_category,
    "Blues"
)

# TRAIN PRIORITY MODEL
train_and_evaluate(
    "Priority",
    y_train_priority,
    y_val_priority,
    "Greens"
)

# BONUS: CHARACTER N-GRAM EXPERIMENT
print("\nCHARACTER N-GRAM BONUS EXPERIMENT")

char_pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(analyzer="char", ngram_range=(2, 5))),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])

for target_name, y_train, y_val in [
    ("Category", y_train_category, y_val_category),
    ("Priority", y_train_priority, y_val_priority)
]:

    char_search = GridSearchCV(
        char_pipeline,
        {"classifier__C": [0.1, 1, 10]},
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1
    )

    char_search.fit(X_train, y_train)

    char_predictions = char_search.predict(X_val)

    char_accuracy = accuracy_score(
        y_val,
        char_predictions
    )

    char_f1 = f1_score(
        y_val,
        char_predictions,
        average="macro"
    )

    print(f"\n{target_name} CHARACTER N-GRAM RESULTS")
    print("Best Parameters:", char_search.best_params_)
    print("Accuracy:", round(char_accuracy, 4))
    print("Macro F1:", round(char_f1, 4))

    results.append({
        "Model": f"Character TF-IDF + Logistic Regression ({target_name})",
        "Accuracy": round(char_accuracy, 4),
        "Macro F1": round(char_f1, 4),
        "Training Time": np.nan,
        "Inference Time Per Ticket": np.nan,
        "Best Parameters": str(char_search.best_params_)
    })

# SAVE ALL RESULTS
results_df = pd.DataFrame(results)

results_df.to_csv(
    data_path / "baseline_results.csv",
    index=False
)

print("\nBASELINE RESULTS SUMMARY")
print(results_df.to_string(index=False))

print("\nBASELINE MODEL TRAINING COMPLETED SUCCESSFULLY")

# FIND 10 MOST CONFUSING CATEGORY PREDICTIONS

category_model = joblib.load(model_path / "category_model.joblib")

category_probabilities = category_model.predict_proba(X_val)

category_predictions = category_model.predict(X_val)

category_confidence = category_probabilities.max(axis=1)

category_confusing = pd.DataFrame({
    "text": X_val.values,
    "actual": y_val_category.values,
    "predicted": category_predictions,
    "confidence": category_confidence
})

category_confusing = category_confusing.sort_values(
    by="confidence",
    ascending=True
).head(10)

category_confusing["reason"] = (
    "The ticket may contain wording that overlaps with another category."
)

category_confusing.to_csv(
    data_path / "category_confusing_tickets.csv",
    index=False
)

print("\nTOP 10 CONFUSING CATEGORY TICKETS")
print(category_confusing.to_string(index=False))
