# Fake News Detector

A machine learning project that classifies news articles as **REAL** or **FAKE** using Natural Language Processing (NLP).

## Overview

This project uses a **TF-IDF Vectorizer** combined with a **Passive Aggressive Classifier** to achieve ~92.82% accuracy on a political news dataset.

## Project Structure

```
fake-news-detector/
├── data/
│   └── news.csv          # Dataset (download separately — see below)
├── notebook/
│   └── fake_news_detector.ipynb
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset

The dataset (`news.csv`) has **7,796 rows × 4 columns**:

| Column | Description |
|--------|-------------|
| `id` | Unique identifier |
| `title` | News headline |
| `text` | Full article text |
| `label` | `REAL` or `FAKE` |

> **Download:** [news.csv from DataFlair](https://drive.google.com/file/d/1er9NJTLUA3qnRuyhfzuN0XUsoIC4a-_q/view)  
> Place it in the `data/` folder before running the notebook.

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/your-username/fake-news-detector.git
cd fake-news-detector
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the dataset

Download `news.csv` (link above) and place it in the `data/` folder.

### 4. Launch Jupyter

```bash
jupyter lab
```

Then open `notebook/fake_news_detector.ipynb`.

## How It Works

1. **TF-IDF Vectorisation** — Converts raw article text into numerical features, filtering English stop words and terms appearing in >70% of documents.
2. **Passive Aggressive Classifier** — An online learning algorithm that updates aggressively on wrong predictions and stays passive on correct ones — well suited for large-scale text classification.
3. **Evaluation** — Accuracy score + confusion matrix + full classification report.

## Results

| Metric | Value |
|--------|-------|
| Accuracy | ~92.82% |
| True Positives | 589 |
| True Negatives | 587 |
| False Positives | 42 |
| False Negatives | 49 |

## Tech Stack

- Python 3.x
- pandas, numpy
- scikit-learn
- matplotlib, seaborn
- Jupyter Lab