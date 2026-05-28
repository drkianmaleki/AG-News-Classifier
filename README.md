# AG News Classifier


![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-blue)
![pytest](https://img.shields.io/badge/tests-pytest-green)
![Docker](https://img.shields.io/badge/Docker-supported-blue)
![NLP](https://img.shields.io/badge/task-text%20classification-purple)

End-to-end news topic classification project using the AG News dataset, TF-IDF features, scikit-learn models, MLflow experiment tracking, pytest tests, Docker support, and an optional Anthropic-powered explanation layer.

## Overview

This project classifies short news articles into one of four AG News categories:

* World
* Sports
* Business
* Sci/Tech

The core classifier is intentionally separated from the language interface. The machine-learning pipeline handles vectorization, training, evaluation, and prediction, while the optional LLM layer helps parse user input and generate natural-language explanations. If no Anthropic API key is provided, the application can still run with deterministic fallback logic.

Example interaction:

> User: "Apple announced a new chip that outperforms competitors in benchmark tests."
>
> Prediction: Sci/Tech
>
> Explanation: The text describes technology, computing hardware, and product innovation.

## Why this project matters

This repository demonstrates a practical ML workflow beyond a single notebook:

* reproducible text-classification pipeline
* TF-IDF feature engineering for sparse text data
* comparison of multiple baseline models
* experiment tracking with MLflow
* model selection based on weighted F1 score
* modular source-code structure
* unit tests with pytest
* Docker-based runtime option
* optional LLM interface without coupling the LLM to the classifier

## Repository structure

```text
AG-News-Classifier/
├── README.md
├── requirements.txt
├── Dockerfile
├── .env.example
├── configs/
│   └── config.yaml
├── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── app.py
├── tests/
│   ├── test_preprocess.py
│   ├── test_model.py
│   └── test_interface.py
├── notebooks/
│   └── exploration.ipynb
└── data/
    └── .gitkeep
```

Data files and local MLflow artifacts are intentionally not committed.

## Architecture

```text
User text
   │
   ▼
Input parser
   │   Optional Anthropic API layer; deterministic fallback if no API key is present
   ▼
TF-IDF vectorizer
   │   Fit on training text and reused for evaluation/inference
   ▼
Best MLflow-tracked model
   │   Selected by weighted F1 score
   ▼
Class prediction
   │
   ▼
Explanation layer
   │   Optional LLM explanation or static template
   ▼
Category + explanation
```

The classifier and LLM interface are deliberately decoupled. The model makes the prediction; the LLM layer only supports interaction and explanation. This keeps the ML system testable, reproducible, and replaceable.

## Dataset

This project uses the AG News topic classification dataset, available on Kaggle:

https://www.kaggle.com/datasets/amananandrai/ag-news-classification-dataset

The dataset contains four classes and the following standard split:

| Split | Samples per class | Total samples |
| ----- | ----------------: | ------------: |
| Train |            30,000 |       120,000 |
| Test  |             1,900 |         7,600 |

Each row contains:

| Column      | Description               |
| ----------- | ------------------------- |
| class index | Integer label from 1 to 4 |
| title       | News headline             |
| description | News article summary      |

Label mapping:

| Index | Label    |
| ----: | -------- |
|     1 | World    |
|     2 | Sports   |
|     3 | Business |
|     4 | Sci/Tech |

Place downloaded files under `data/raw/`. Dataset files are not committed to this repository.

## Installation

Clone the repository:

```bash
git clone https://github.com/drkianmaleki/AG-News-Classifier.git
cd AG-News-Classifier
```

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# .venv\Scripts\activate   # Windows PowerShell
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Optional: create a local environment file for LLM-powered explanations:

```bash
cp .env.example .env
# Add ANTHROPIC_API_KEY to .env if using the Anthropic interface
```

## Usage

Preprocess data:

```bash
python src/preprocess.py
```

Train models and log experiments to MLflow:

```bash
python src/train.py
```

Evaluate trained models:

```bash
python src/evaluate.py
```

View MLflow runs locally:

```bash
mlflow ui
```

Run the application interface:

```bash
python src/app.py
```

Run tests:

```bash
pytest tests/ -v
```

## Docker

Build the image:

```bash
docker build -t ag-news-classifier .
```

Run the app:

```bash
docker run --rm ag-news-classifier
```

Run with an environment file for optional LLM explanations:

```bash
docker run --rm --env-file .env ag-news-classifier
```

## Results

Five model configurations were trained and tracked with MLflow on the AG News dataset.

| Model                          |   Accuracy | Weighted F1 |   Macro F1 |  Precision |
| ------------------------------ | ---------: | ----------: | ---------: | ---------: |
| **Logistic Regression, C=1.0** | **0.9077** |  **0.9075** | **0.9075** | **0.9074** |
| Logistic Regression, C=0.1     |     0.9003 |      0.9000 |     0.9000 |     0.9000 |
| LinearSVC, C=1.0               |     0.9048 |      0.9046 |     0.9046 |     0.9045 |
| Random Forest, 100 trees       |     0.8656 |      0.8650 |     0.8650 |     0.8653 |
| Naive Bayes                    |     0.8929 |      0.8925 |     0.8925 |     0.8924 |

Best model: **Logistic Regression, C=1.0**, selected by highest weighted F1 score.

The result is consistent with expectations for TF-IDF text classification: linear models typically perform well on high-dimensional sparse features, while tree-based methods often struggle with this representation.

## Testing

The pytest suite covers the main project layers:

* preprocessing behavior
* model output shape and type
* minimum performance expectations
* interface behavior and fallback logic

Run:

```bash
pytest tests/ -v
```

## Project reflection

The main technical challenge was keeping the vectorization pipeline consistent across training, evaluation, and inference. The TF-IDF vocabulary must be fit on training data only and then reused with `transform` for validation, test, and application inputs. This prevents leakage while keeping the deployed prediction path aligned with the training path.

The MLflow integration makes model comparison reproducible by logging parameters, metrics, and artifacts for each run. The best run can then be selected programmatically rather than manually.

## Future work

Potential improvements:

* add a lightweight Streamlit or Gradio interface
* add hyperparameter search with MLflow autologging
* fine-tune a small transformer model such as DistilBERT
* add a GitHub Actions workflow for automated tests
* package the project as an installable Python module

## Professional focus

This project is part of a machine-learning portfolio focused on reproducible applied ML, NLP, model evaluation, and deployment-aware project structure.
