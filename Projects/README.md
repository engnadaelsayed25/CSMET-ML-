# Spam Detector (Naive Bayes)

A Machine Learning project that classifies text messages as **spam** or **ham** (normal), with a simple web interface built with Streamlit.

## How it works
1. Messages are cleaned (lowercase, remove links, numbers and punctuation).
2. Text is converted to numbers using **TF-IDF** (unigrams + bigrams, English stop words removed).
3. A **Multinomial Naive Bayes** model is trained on 80% of the data and tested on the other 20%.
4. The user types a message in the app and gets a prediction with its probability.

## Dataset
SMS Spam Collection: 5,572 messages labeled `spam` or `ham` (`sms.tsv`).

## Results (test set)
| Metric | Value |
|---|---|
| Accuracy | 0.979 |
| Precision | 0.977 |
| Recall | 0.866 |
| F1-score | 0.918 |

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py`: training code and the Streamlit interface
- `sms.tsv`: dataset
- `requirements.txt`: required libraries

> The prediction is an estimate from the model, not a guarantee.
