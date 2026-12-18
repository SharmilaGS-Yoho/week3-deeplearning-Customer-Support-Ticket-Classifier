# Customer Support Ticket Classifier

Week 3 Deep Learning and NLP Project.

## 1. Project Overview

This project classifies customer support tickets using their text descriptions.

It predicts two outputs:

- **Category:** Account, Billing, Delivery, Subscription, Technical
- **Priority:** High, Medium, Low

The project compares TF-IDF + Logistic Regression with fine-tuned DistilBERT and provides a FastAPI prediction service.

## 2. Dataset Preparation

- Total tickets: 559
- Training samples: 391
- Validation samples: 84
- Test samples: 84
- Text cleaning: lowercase conversion, whitespace trimming and duplicate removal.
- Split: stratified approximately 70/15/15.

**Data source:** Synthetic dataset generated using Python templates. No external public dataset was used.

## 3. TF-IDF Baseline Model

Separate TF-IDF + Logistic Regression models were trained for category and priority classification.

Hyperparameters were tuned using GridSearchCV with 5-fold cross-validation.

### Validation Results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Category - Word TF-IDF | 1.0000 | 1.0000 |
| Priority - Word TF-IDF | 0.7381 | 0.7211 |
| Category - Character TF-IDF | 1.0000 | 1.0000 |
| Priority - Character TF-IDF | 0.7143 | 0.6985 |

## 4. DistilBERT Model

Two separate DistilBERT models were fine-tuned:

- Category classification
- Priority classification

Training configuration:
- Model: distilbert-base-uncased
- Epochs: 3
- Batch size: 8
- Learning rate: 2e-5
- Maximum sequence length: 128

### Test Results

| Task | Accuracy | Macro F1 |
|---|---:|---:|
| Category | 0.9762 | 0.9741 |
| Priority | 0.7976 | 0.7997 |

### Model Comparison

The TF-IDF category model achieved 100% test accuracy and was faster than DistilBERT.

DistilBERT achieved slightly better priority classification results than TF-IDF, but required substantially more training and inference time.

The API uses a hybrid approach:
- TF-IDF + Logistic Regression for category prediction.
- DistilBERT for priority prediction.

The dataset is synthetic, so evaluation on real-world support tickets is recommended before production deployment.

## 5. Project Structure

- `data/` - Dataset splits and evaluation results.
- `models/` - Saved TF-IDF models.
- `src/Task1_Data_Preparation.py` - Dataset preparation.
- `src/Task2_BaselineModel.py` - TF-IDF baseline training.
- `src/Task3_FineTune.py` -