# Heart-Disease-Prediction

A machine learning project that predicts whether a person is at risk of heart disease based on health and clinical parameters. The trained model is served through a simple web app so that anyone can enter values and get a prediction instantly.

> **Live demo:** [Add your deployed app link here]

## Problem Statement

Heart disease is one of the leading causes of death worldwide, and early detection can save lives. This project uses patient data to build a classification model that predicts the likelihood of heart disease from factors such as age, blood pressure, cholesterol, and heart rate.

## Dataset

- **File:** `heart.csv`
- **Source:** (https://www.kaggle.com/datasets/arezaei81/heartcsv)
- **Size:** [N] records and [N] features
- **Target:** whether the patient has heart disease (1) or not (0)

Typical features include age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, maximum heart rate, and exercise-induced angina.

## Approach

1. **Data cleaning and exploration:** checked for missing values and duplicates, and explored feature distributions and correlations.
2. **Preprocessing:** scaled numerical features with `StandardScaler` (saved as `scaler.pkl`).
3. **Model training:** trained a [Logistic Regression / Random Forest / other] classifier.
4. **Evaluation:** measured accuracy, precision, recall, and F1-score on a held-out test set.
5. **Deployment:** saved the trained model (`heart_disease_model.pkl`) and built a web app (`app.py`) for predictions.

## Results

| Metric    | Score |
|-----------|-------|
| Accuracy  | XX%   |
| Precision | XX%   |
| Recall    | XX%   |
| F1-score  | XX%   |

## Project Structure

```
├── app.py                    # Web app for predictions
├── heart.csv                 # Dataset
├── heart_disease_model.pkl   # Trained model
├── scaler.pkl                # Fitted scaler used for preprocessing
├── requirements.txt          # Python dependencies
└── README.md
```

## Tech Stack

- Python
- Pandas, NumPy
- Scikit-learn
- Streamlit

## How to Run Locally

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/your-repo-name.git
   cd your-repo-name
   ```

2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Start the app:
   ```bash
   streamlit run app.py
   ```

4. Open the link shown in the terminal (usually `http://localhost:8501`).

## Future Improvements

- Try more models (e.g. XGBoost) and compare them with cross-validation
- Tune hyperparameters to improve recall, since missing a positive case matters most
- Add feature-importance charts to explain predictions
- Train on a larger and more diverse dataset

## Disclaimer

This project is for educational purposes only and is not a medical diagnostic tool. Always consult a qualified doctor for health concerns.

## Author

**Astha Zutshi**
BCA (AI & Data Science) student, Graphic Era Deemed to be University
[LinkedIn](https://www.linkedin.com/in/your-profile) | [GitHub](https://github.com/your-username)
