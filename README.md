# Title Generator with ML

A simple YouTube title generation project using TensorFlow/Keras and an LSTM language model.

## Project Overview

This project trains a next-word prediction model on YouTube video titles from the `Entertainment` category and uses it to generate new title text from a seed phrase.

Data sources used:
- `USvideos.csv`
- `CAvideos.csv`
- `GBvideos.csv`
- `US_category_id.json`
- `CA_category_id.json`
- `GB_category_id.json`

## Pipeline

1. `preprocess_titles.py`
- Loads CSV and category metadata files.
- Maps `category_id` to human-readable category title.
- Merges US/CA/GB datasets, removes duplicate `video_id` rows.
- Filters `Entertainment` titles and cleans text (lowercase, punctuation removal, ASCII normalization).

2. `tokenization.py`
- Fits a Keras `Tokenizer` on cleaned corpus.
- Builds incremental n-gram token sequences.

3. `sequence_preparation.py`
- Pads token sequences.
- Splits predictors and labels.
- One-hot encodes labels.

4. `train_model.py`
- Builds and trains an LSTM model:
  - `Embedding(total_words, 10)`
  - `LSTM(100)`
  - `Dropout(0.1)`
  - `Dense(total_words, activation='softmax')`
- Trains for 20 epochs.

5. `text_generation.py`
- Generates text by repeatedly predicting the next word and appending it to the seed input.

## Requirements

- Python 3.10 or 3.11 recommended
- TensorFlow 2.15.x
- Keras 2.15.x
- NumPy
- Pandas
- absl-py

Install dependencies:

```powershell
python -m pip install tensorflow keras numpy pandas absl-py
```
