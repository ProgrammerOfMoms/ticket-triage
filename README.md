# Ticket Triage

A small text classifier for English support tickets. It suggests **access**, **billing** or **technical** and leaves uncertain requests for a person to review.

```console
$ python triage.py predict "I was charged twice"
Route: billing
  billing      0.469
  technical    0.267
  access       0.264

$ python triage.py predict "I want my money back"
Route: manual review
No matching vocabulary
```

Both messages are about money. Only the first shares useful words with the training examples. This makes the second a useful failure case for a word-based classifier.

## Quick start

Use **Python 3.12** in a fresh virtual environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python triage.py predict "The app freezes during sync"
python triage.py evaluate
python triage.py evaluate --threshold 0.50
python -m unittest
```

The model trains locally on each run. You can edit [train.csv](data/train.csv) and immediately see how predictions change.

## How it works

The scikit-learn pipeline learns a TF-IDF vocabulary of words and word pairs from the training split, then fits a logistic regression classifier. The highest score wins unless it falls below the threshold or the request has no known terms.

The default threshold of **0.43** is illustrative. Scores from this tiny dataset are poorly suited to estimating real-world risk.

## Example evaluation

The repository includes 36 synthetic training tickets and 12 separate [test tickets](data/test.csv), evenly split across three categories. Running the example with scikit-learn 1.10.0 produced these results.

| Policy | Assigned | Correctly assigned | Sent for review |
| --- | ---: | ---: | ---: |
| Always take the highest score | 12 | 10 | 0 |
| Require known words and a score of at least 0.43 | 7 | 7 | 5 |

The review rule catches both mistakes but also defers three correct predictions. The sample is too small to estimate production performance.

## Try another dataset

Supply two UTF-8 CSV files with `label,text` columns and at least two training classes. Quote messages containing commas. Keep the splits independent. Evaluation rejects exact case-insensitive matches between training and test messages.

```sh
python triage.py --train data/train.csv evaluate --test data/test.csv
```
