@"
# Customer Support Ticket Classifier

Week 3 Deep Learning and NLP Project.

## Project Overview

This project classifies customer support tickets into:
- **Category:** Account, Billing, Delivery, Subscription, Technical
- **Priority:** High, Medium, Low

## Task 1: Dataset Preparation

- Total tickets: 559
- Training: 391
- Validation: 84
- Testing: 84
- Text cleaning: lowercase conversion, whitespace trimming, duplicate removal.
- Split: stratified approximately 70/15/15.

**Data source:** Synthetic dataset generated using Python templates. No external public dataset was used.

## Task 2: TF-IDF Baseline Model

Separate TF-IDF and Logistic Regression pipelines were trained for category and priority prediction.

Hyperparameters were tuned using GridSearchCV with 5-fold cross-validation.

### Validation Results

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Category - Word TF-IDF | 1.0000 | 1.0000 |
| Priority - Word TF-IDF | 0.7381 | 0.7211 |
| Category - Character TF-IDF | 1.0000 | 1.0000 |
| Priority - Character TF-IDF | 0.7143 | 0.6985 |

The category results may be influenced by distinctive category-related wording in the synthetic dataset. Further evaluation on real-world tickets is recommended.

## Project Structure

- `data/` - Dataset, train/validation/test splits, and evaluation reports.
- `models/` - Saved category and priority baseline models.
- `src/Task1_Data_Preparation.py` - Dataset preparation.
- `src/Task2_BaselineModel.py` - TF-IDF baseline training and evaluation.
- `test/` - Project tests.

## How to Run

Install dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib joblib