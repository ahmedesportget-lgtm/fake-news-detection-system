# Fake News Detection System

A small Flask application that classifies news article text as `FAKE` or `REAL`.
It trains a scikit-learn pipeline on the included dataset and can extract an
article text from a URL before making a prediction.

## How it works

The training script builds a pipeline with:

1. `TfidfVectorizer` using English stop words.
2. `MultinomialNB` for classification.

The data is split into training and test sets (80/20). The script prints a
classification report and confusion matrix, then saves the trained pipeline to
`models/model.pickle`.

The Flask app loads that model. On the home page, submit a publicly accessible
news article URL; the app extracts the article text with `newspaper3k` and
displays the model's predicted label. The classifier uses the full extracted
text, so no NLTK tokenizer data download is required.

## Dataset

The project includes `datasets/fake_or_real_news.csv`, with columns `id`,
`title`, `text`, and `label`. Labels in the data are `FAKE` and `REAL`.

The dataset is also available from
[Kaggle](https://www.kaggle.com/datasets/hassanamin/textdb3).

## Setup

Use Python and create a virtual environment from the project directory:

```bash
python -m venv .venv
```

Activate it:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Train the model

From the project directory, run:

```bash
python fake_news_detection.py
```

The script creates `models/` if needed and writes `models/model.pickle`.
This generated model is ignored by Git, so train it after setting up a fresh
checkout before starting the web app.

## Run the web app

```bash
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in a browser. The app uses
port `5000` by default; set the `PORT` environment variable to use another port.

## Project files

```text
app.py                              Flask web application
fake_news_detection.py             Model training and evaluation
datasets/fake_or_real_news.csv     Training dataset
models/model.pickle                Generated trained model (Git-ignored)
templates/main.html                Web form and prediction display
static/css/style.css               Page styles
Fake_News_Detection_system.ipynb   Jupyter notebook
requirements.txt                   Python dependencies
```

## Notes

- The train/test split is randomized, so evaluation results can vary between
  runs.
- Predictions reflect patterns learned from this dataset; they are not a
  verification of an article's claims or source.
- Article extraction requires the submitted URL to be reachable and compatible
  with `newspaper3k`.
