# AI-Based Student Performance Predictio

## 🚀 Live Demo

[Click here to use the Student Performance Prediction App](https://ai-based-student-performance-prediction-d8wg2wf8eyte5tvqqqzto7.streamlit.app/)

## Project Overview
An interactive Machine Learning application that predicts whether a student is likely to pass or fail based on academic and lifestyle-related features.

The project uses two classification algorithms:
- Logistic Regression
- Random Forest

It also provides an interactive Streamlit dashboard for entering student details and viewing predictions.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Pytest
- Git and GitHub

## Project Features
- Data loading and preprocessing
- Exploratory Data Analysis (EDA)
- Missing-value handling
- Feature engineering and scaling
- Logistic Regression model training
- Random Forest model training
- Model evaluation using accuracy, precision, recall and F1-score
- Confusion matrices and ROC curves
- Interactive Streamlit prediction dashboard
- Automated testing using Pytest

## Project Structure

```text
AI_Project/
│
├── data/
│   └── raw/
├── models/
├── notebooks/
├── reports/
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── models/
│   └── streamlit/
├── tests/
├── check_inference.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Machine Learning Models

Two classification models were trained and evaluated:

1. Logistic Regression
2. Random Forest Classifier

The models predict student performance as:
- Pass
- Fail

## Model Evaluation

The recorded evaluation results were:

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 83.33% | 100% |
| Precision | 75% | 100% |
| Recall | 100% | 100% |
| F1-score | 85.71% | 100% |

**Note:** These results are based on a very small dataset of 30 records, with only 6 records in the test set. Therefore, the results are preliminary and should not be interpreted as evidence of real-world predictive performance.

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/Shivani-tech121/AI-Based-Student-Performance-Prediction.git
```

### 2. Navigate to the project folder

```bash
cd AI-Based-Student-Performance-Prediction
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Streamlit dashboard

```bash
python -m streamlit run src/streamlit/app.py
```

Open the local URL displayed in the terminal.

## Testing

Run the automated tests using:

```bash
python -m pytest tests/ -q
```

**Current test result:** 18 tests passed with 1 warning.

## Future Enhancements
- Use a larger and more diverse student dataset.
- Improve model generalization.
- Add more machine learning algorithms.
- Enhance dashboard visualizations.
- Deploy the application online.

## Author

**Uppari Shivani**

GitHub: https://github.com/Shivani-tech121

---

*This project was developed to demonstrate data preprocessing, machine learning, model evaluation and interactive application development.*
