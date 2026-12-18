
import pandas as pd
import random
from pathlib import Path
from sklearn.model_selection import train_test_split

random.seed(42)

# PROJECT PATHS
base_path = Path(__file__).resolve().parent.parent
data_path = base_path / "data"
data_path.mkdir(parents=True, exist_ok=True)

# EXISTING TICKET TEMPLATES
ticket_templates = {
    "Account": [
        "Unable to reset my password",
        "I cannot log in to my account",
        "My account has been locked",
        "Please help me update my profile",
        "I cannot change my registered email",
        "My account verification is failing",
        "I forgot my account password",
        "Unable to access my account settings",
        "My login credentials are not working",
        "I need help recovering my account",
        "I cannot update my personal details",
        "My account access is blocked"
    ],
    "Billing": [
        "Payment deducted twice from my account",
        "I have not received my refund",
        "My invoice contains an incorrect amount",
        "I was charged an extra fee",
        "My payment transaction failed",
        "Please explain my latest bill",
        "I want to request a billing correction",
        "The subscription payment was unsuccessful",
        "My credit card payment was rejected",
        "I was billed for a cancelled order",
        "The payment receipt is missing",
        "I need help with an incorrect charge"
    ],
    "Technical": [
        "Application crashes when I open it",
        "The website is loading very slowly",
        "I am getting an internal server error",
        "Unable to upload my documents",
        "The application keeps freezing",
        "The page is showing a blank screen",
        "I am facing a technical error",
        "The mobile application is not working",
        "The website is not responding",
        "I cannot download my files",
        "The application shows an unexpected error",
        "My dashboard is not loading properly"
    ],
    "Subscription": [
        "I want to cancel my subscription",
        "Please upgrade my subscription plan",
        "My subscription expired unexpectedly",
        "I cannot renew my subscription",
        "I want to change my current plan",
        "Please explain the subscription benefits",
        "My subscription renewal failed",
        "I want to deactivate auto renewal",
        "How can I downgrade my plan",
        "I want to activate a new subscription",
        "My premium membership is not active",
        "Please help me with my subscription"
    ],
    "Delivery": [
        "My order has not been delivered",
        "The delivery is delayed",
        "I received the wrong product",
        "My package arrived damaged",
        "I want to track my order",
        "The delivery status is not updating",
        "My order is missing",
        "Please reschedule my delivery",
        "The courier has not contacted me",
        "My package was delivered to the wrong address",
        "I received an incomplete order",
        "Please provide an update on my shipment"
    ]
}

# PRIORITY CONTEXT
priority_context = {
    "High": [
        "This is urgent and is preventing an essential task. Please resolve it immediately.",
        "This issue is causing a serious service disruption and needs immediate attention.",
        "I cannot continue an important activity because of this problem. Please treat it as critical.",
        "This problem is affecting an important operation and requires urgent investigation.",
        "The issue is causing a major disruption. Please prioritize it immediately."
    ],
    "Medium": [
        "This issue is affecting my normal use of the service. Please investigate it soon.",
        "I am experiencing inconvenience and would appreciate a timely resolution.",
        "This problem is affecting part of my work. Please look into it.",
        "The service is not working as expected. Please resolve it as soon as possible.",
        "I need assistance with this issue during normal support hours."
    ],
    "Low": [
        "This is a general request and does not affect my normal activities.",
        "There is no urgent impact. Please address this when convenient.",
        "I would like some information about this issue whenever possible.",
        "This is a minor inconvenience and can be handled during routine support.",
        "Please review this non-urgent request when you have time."
    ]
}

# LOAD EXISTING DATASET
existing_path = data_path / "support_tickets.csv"

if existing_path.exists():
    existing_df = pd.read_csv(existing_path)

elif all(
    (data_path / filename).exists()
    for filename in ["train.csv", "validation.csv", "test.csv"]
):
    existing_df = pd.concat([
        pd.read_csv(data_path / "train.csv"),
        pd.read_csv(data_path / "validation.csv"),
        pd.read_csv(data_path / "test.csv")
    ], ignore_index=True)

else:
    raise FileNotFoundError(
        "Existing support_tickets.csv or all three split CSV files are required."
    )

existing_df = existing_df[["text", "category", "priority"]]

# CLEAN EXISTING DATA
existing_df["text"] = (
    existing_df["text"].astype(str).str.lower().str.strip()
)

existing_df["category"] = existing_df["category"].astype(str).str.strip()
existing_df["priority"] = existing_df["priority"].astype(str).str.strip()

existing_df = existing_df.dropna(
    subset=["text", "category", "priority"]
)

existing_df = existing_df[
    existing_df["text"] != ""
]

existing_df = existing_df.drop_duplicates(
    subset=["text"]
).reset_index(drop=True)

# GENERATE ADDITIONAL UNIQUE TICKETS
new_tickets = []

closing_phrases = [
    "Please help me.",
    "I need assistance.",
    "Kindly investigate this.",
    "Please check this problem.",
    "I would appreciate your support."
]

for category, templates in ticket_templates.items():

    for topic in templates:

        for priority, contexts in priority_context.items():

            for context in contexts:

                for closing in closing_phrases:

                    text = (
                        f"{topic}. {context} {closing}"
                    ).lower().strip()

                    new_tickets.append({
                        "text": text,
                        "category": category,
                        "priority": priority
                    })

# SHUFFLE GENERATED TICKETS
random.shuffle(new_tickets)

# COMBINE EXISTING AND NEW TICKETS
combined_df = existing_df.copy()

existing_texts = set(combined_df["text"])

for ticket in new_tickets:

    if len(combined_df) >= 559:
        break

    if ticket["text"] not in existing_texts:

        combined_df = pd.concat(
            [combined_df, pd.DataFrame([ticket])],
            ignore_index=True
        )

        existing_texts.add(ticket["text"])

# CHECK FINAL DATASET SIZE
if len(combined_df) < 500:
    raise ValueError(
        f"Only {len(combined_df)} unique tickets were created. "
        "More ticket variations are required."
    )

# FINAL CLEANING
combined_df = combined_df.drop_duplicates(
    subset=["text"]
).dropna(
    subset=["text", "category", "priority"]
).reset_index(drop=True)

# CREATE STRATIFICATION LABEL
combined_df["stratify_key"] = (
    combined_df["category"] + "_" + combined_df["priority"]
)

# CHECK STRATIFICATION GROUP COUNTS
if combined_df["stratify_key"].value_counts().min() < 2:
    raise ValueError(
        "At least two examples per category-priority combination are required."
    )

# SPLIT INTO TRAIN AND TEMPORARY DATA
train_df, temp_df = train_test_split(
    combined_df,
    test_size=0.30,
    random_state=42,
    stratify=combined_df["stratify_key"]
)

# SPLIT TEMPORARY DATA INTO VALIDATION AND TEST
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["stratify_key"]
)

# REMOVE TEMPORARY STRATIFICATION COLUMN
combined_df = combined_df.drop(columns=["stratify_key"])
train_df = train_df.drop(columns=["stratify_key"])
val_df = val_df.drop(columns=["stratify_key"])
test_df = test_df.drop(columns=["stratify_key"])

# SAVE DATASETS
combined_df.to_csv(
    data_path / "support_tickets.csv",
    index=False
)

train_df.to_csv(
    data_path / "train.csv",
    index=False
)

val_df.to_csv(
    data_path / "validation.csv",
    index=False
)

test_df.to_csv(
    data_path / "test.csv",
    index=False
)

# DATASET SUMMARY
print("\nDATASET SUMMARY")
print("----------------------------")
print("Original tickets:", len(existing_df))
print("New unique tickets:", len(combined_df) - len(existing_df))
print("Total tickets:", len(combined_df))

print("\nCATEGORY DISTRIBUTION")
print(combined_df["category"].value_counts())

print("\nPRIORITY DISTRIBUTION")
print(combined_df["priority"].value_counts())

print("\nDATA SPLIT SUMMARY")
print("Training rows:", len(train_df))
print("Validation rows:", len(val_df))
print("Testing rows:", len(test_df))

print("\nTRAINING CATEGORY DISTRIBUTION")
print(train_df["category"].value_counts())

print("\nTRAINING PRIORITY DISTRIBUTION")
print(train_df["priority"].value_counts())

print("\nVALIDATION CATEGORY DISTRIBUTION")
print(val_df["category"].value_counts())

print("\nVALIDATION PRIORITY DISTRIBUTION")
print(val_df["priority"].value_counts())

print("\nTEST CATEGORY DISTRIBUTION")
print(test_df["category"].value_counts())

print("\nTEST PRIORITY DISTRIBUTION")
print(test_df["priority"].value_counts())

print("\nDATASET PREPARATION COMPLETED SUCCESSFULLY")
