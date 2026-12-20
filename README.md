# Email Spam Detection

A beginner-friendly Machine Learning project that classifies a text message as Spam or Ham.

## Technologies
- Python
- Streamlit (user interface)
- scikit-learn
- TF-IDF (converts text into numerical features)
- Multinomial Naive Bayes (classification algorithm)

## Run on Windows
1. Extract the ZIP file.
2. Open the project folder.
3. Click the folder address bar, type `cmd`, and press Enter.
4. Install the required libraries:
   `pip install -r requirements.txt`
5. Run the project:
   `streamlit run app.py`
6. The app opens in your browser.

## How it works
1. The program has example messages labeled Spam or Ham.
2. TF-IDF converts the text into numbers.
3. Naive Bayes learns from the labeled examples.
4. Streamlit lets the user enter a message and see the prediction.

## Important
This is a small educational prototype. Its sample dataset is intentionally tiny and should not be used as a real spam filter. A stronger version should use a larger labeled dataset and report Accuracy, Precision, Recall, F1-score, and a Confusion Matrix.
