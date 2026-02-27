
# **NLPpj1: BBC News Text Classification with ML, DL, and BERT**

## Overview

This project presents a **systematic comparative study of text classification approaches** on the **BBC News dataset**, covering three major paradigms in Natural Language Processing:

* **Traditional Machine Learning (ML)**
  Bag-of-Words (BoW) and TF-IDF with classical classifiers
* **Deep Learning (DL)**
  Word2Vec-based neural network models
* **Transformer-based Models**
  Fine-tuned BERT with attention visualization

The task is formulated as a **5-class multi-class text classification problem**, and the goal is to analyze **performance, strengths, and failure modes** across different model families.

---

## Project Structure

```text
.
├── BBC_ML/
│   ├── src/
│   │   ├── clean.py
│   │   ├── config.py
│   │   ├── dataio.py
│   │   ├── evaluate.py
│   │   ├── features.py
│   │   ├── run_ml.py
│   │   ├── train_ml.py
│   │   └── utils.py
│   ├── result/
│   │   ├── reports/
│   │   │   ├── bow/
│   │   │   └── tfidf/
│   │   └── error_repo/
│   │       ├── error_repo_bow*.json
│   │       └── error_repo_tfidf*.json
│   └── feature_analysis.ipynb
│   Traditional ML baselines (BoW / TF-IDF + classical classifiers)
│
├── BBC_DL/
│   ├── src/
│   │   ├── config.py
│   │   ├── data.py
│   │   ├── embeddings.py
│   │   ├── models.py
│   │   ├── train.py
│   │   ├── train_utils.py
│   │   └── trainer.py
│   └── outputs/
│       ├── eval_*.json
│       └── metrics_*.json
│   Deep learning models using Word2Vec embeddings
│   (ANN / CNN / RNN / LSTM)
│
├── BBC_Bert/
│   ├── src/
│   │   ├── config.py
│   │   ├── data.py
│   │   ├── train.py
│   │   └── evaluate.py
│   ├── outputs/
│   │   ├── eval_bert.json
│   │   └── metrics_bert.json
│   ├── bertviz_repo/
│   └── vis_bert.py
│   Transformer-based model using BERT
│   (fine-tuning, evaluation, attention visualization)
│
├── EDA/
│   └── BBC_EDA.ipynb
│   Exploratory data analysis
│
├── data/
│   ├── bbc_text_cls.csv
│   └── splits/
│       └── splits.json
│
├── requirements.txt
└── README.md
```

---

## Environment Setup

It is recommended to create and activate a clean Python environment before running any experiments.

```bash
conda create -n nlp python=3.10 -y
conda activate nlp
pip install -r requirements.txt
```

---

## How to Run Experiments

### 1. Traditional Machine Learning (BoW / TF-IDF)

Run all traditional ML baselines, including:

* Logistic Regression
* Linear SVM
* Naive Bayes
* Random Forest

```bash
cd BBC_ML
python -m src.run_ml
```

#### Outputs

Metrics are saved to:

```text
BBC_ML/result/reports/
├── bow/
│   ├── linear_svm_metrics.json
│   ├── logistic_regression_metrics.json
│   ├── naive_bayes_metrics.json
│   └── random_forest_metrics.json
└── tfidf/
    ├── linear_svm_metrics.json
    ├── logistic_regression_metrics.json
    ├── naive_bayes_metrics.json
    └── random_forest_metrics.json
```

Each metrics file includes:

* Accuracy
* Macro Precision / Recall / F1-score
* AUC (OVR, macro)
* Confusion Matrix

#### Error Analysis (ML)

Misclassified samples are automatically recorded in:

```text
BBC_ML/result/error_repo/
```

Each JSON file corresponds to one model and contains:

* `text`: original news article
* `truth`: ground-truth label
* `predict`: predicted label
* `confidence`: model confidence for the predicted class

---

### 2. Deep Learning (Word2Vec + ANN / CNN / RNN / LSTM)

Deep learning models are trained using **pretrained Word2Vec embeddings**.

```bash
cd BBC_DL
```

#### Training

```bash
python -m src.train --model ann
```

Available models:

* `ann`
* `cnn`
* `rnn`
* `lstm`

The best-performing checkpoint is saved automatically during training.

#### Evaluation

```bash
python -m src.evaluate --model ann
```

Evaluation results are saved to:

```text
BBC_DL/outputs/
```

---

### 3. Transformer-Based Model (BERT)

Fine-tune and evaluate a **BERT-based classifier**.

```bash
cd BBC_Bert
```

#### Training

```bash
python -m src.train
```

#### Evaluation

```bash
python -m src.evaluate
```

Main output files:

```text
BBC_Bert/outputs/
├── eval_bert.json
└── metrics_bert.json
```

#### Attention Visualization

BERT attention patterns can be visualized using **BertViz**:

```bash
python vis_bert.py
```

This enables qualitative inspection of token-level attention behaviors.

---

## Evaluation Metrics

All models are evaluated using:

* Accuracy
* Macro-averaged Precision
* Macro-averaged Recall
* Macro-averaged F1-score
* AUC
* Confusion Matrix

---

## Dataset

**BBC News Dataset** (Kaggle):
[https://www.kaggle.com/datasets/hgultekin/bbcnewsarchive](https://www.kaggle.com/datasets/hgultekin/bbcnewsarchive)

The dataset is placed under:

```text
data/bbc_text_cls.csv
```

Train/test splits are stored in:

```text
data/splits/splits.json
```

---

## Reproducibility Notes

* Fixed random seeds are used for ML experiments.
* Train/test splits are cached for consistent comparison.
* Model outputs and checkpoints are excluded from version control.
* Error repositories enable systematic qualitative analysis of model failures.

---

## Notes

* This project follows standard ML research practices:

  * code versioned
  * data and outputs separated
  * results reproducible via scripts
* The repository is designed for **coursework, experimentation, and research extension**.

