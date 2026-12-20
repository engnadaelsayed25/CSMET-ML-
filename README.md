# Spam Detection (Machine Learning project)

A text classifier that decides whether a message is **spam** or **ham** (normal).
Built for the Machine Learning course project.

**Student:** Ayman Mohamed

## What it does

1. Loads a labelled dataset of messages (`spam.csv`, 5574 messages: 4827 ham / 747 spam).
2. Splits it into 80% training and 20% testing.
3. Turns each message into word-count numbers with `CountVectorizer`.
4. Trains a `MultinomialNB` (Naive Bayes) classifier on the training half.
5. Measures the result on the test half, which the model never saw.

## Why Naive Bayes

Naive Bayes is the standard first model for text classification. It is fast, it
works well with word counts, and it is easy to explain: for every word it
estimates how much more likely that word is to appear in spam than in ham, then
adds those probabilities up for the whole message.

## Results

| Metric | Score |
|---|---|
| Accuracy | 0.9848 |
| Precision (spam) | 0.9783 |
| Recall (spam) | 0.9060 |
| F1-score (spam) | 0.9408 |

Per class:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| ham | 0.99 | 1.00 | 0.99 | 966 |
| spam | 0.98 | 0.91 | 0.94 | 149 |

**Reading the numbers:** out of 149 real spam messages in the test set the model
caught 135 and missed 14. Precision is higher than recall because some spam
contains words that never appeared in the training messages, so those messages
look more like normal text to the model.

## How to run

```bash
pip install -r requirements.txt
python spam_filter.py
```

## Files

| File | What it is |
|---|---|
| `spam_filter.py` | The whole pipeline in one script, commented step by step |
| `spam.csv` | The dataset (`label`, `message`) |
| `requirements.txt` | The two libraries needed |

## Possible next improvements

- Use `TfidfVectorizer` instead of raw counts, so very common words count less.
- Remove stop words and punctuation before vectorising.
- Compare against `LogisticRegression`.
