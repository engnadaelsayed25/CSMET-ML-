# NLP Spam Message Detector

A simple Machine Learning project that uses Natural Language Processing (NLP) to classify SMS messages as **Spam** or **Ham (Not Spam)**.

## Project Overview

This project aims to identify unwanted SMS messages using text preprocessing and Machine Learning techniques.

## Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit

## How It Works

1. Load the SMS dataset.
2. Convert messages to lowercase.
3. Remove punctuation and numbers.
4. Tokenize text messages.
5. Remove English stop words.
6. Convert text into numerical features using TF-IDF.
7. Train a Multinomial Naive Bayes classifier.
8. Predict whether a message is Spam or Ham.
9. Display prediction confidence.

## Dataset

The dataset was created manually for this project and is stored in the `spam.csv` file.

It contains SMS messages labeled as Spam or Ham (Not Spam).

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd NLP-Spam-Detector
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Model Evaluation

Run the following command to train and evaluate the model:

```bash
python main.py
```

The program displays the model accuracy and classification report.

## Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

Enter an SMS message and click **Analyze Message** to check whether it is Spam or Ham.

## Project Structure

```text
NLP-Spam-Detector/
│
├── app.py
├── main.py
├── spam.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## Notes

- The model is trained when the Streamlit application starts.
- The `main.py` file is used for model evaluation.
- The `app.py` file provides the interactive Streamlit interface.