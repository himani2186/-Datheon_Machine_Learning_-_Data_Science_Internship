# Machine Learning Internship – Project Portfolio

## Overview

This repository contains four machine learning projects completed as part of my Machine Learning Internship. Each task focuses on a different machine learning problem, covering the complete workflow from data preprocessing and exploratory data analysis (EDA) to model training, evaluation, and prediction.

The projects demonstrate practical experience with supervised learning, regression, classification, ensemble learning, natural language processing, and model evaluation using Python.

## Projects Included

| Task | Project Name | Machine Learning Type |
|---|---|---|
| Task 1 | Iris Flower Classification | Multi-class Classification |
| Task 2 | Real Estate Housing Price Prediction | Regression |
| Task 3 | Predictive Customer Churn Classifier | Binary Classification |
| Task 4 | NLP Sentiment Classification | Text Classification |

---

# Technology Stack

### Programming Language
- Python

### Libraries and Frameworks
- Pandas – Data manipulation and analysis
- NumPy – Numerical operations
- Matplotlib – Data visualization
- Seaborn – Statistical visualization
- Scikit-learn – Machine learning algorithms and evaluation
- NLTK – Natural Language Processing
- Imbalanced-learn – Handling imbalanced datasets using SMOTE
- XGBoost – Gradient boosting
- Joblib – Saving and loading trained models

### Development Environment
- Jupyter Notebook
- Visual Studio Code
- Git and GitHub

---

# Installation and Setup

## 1. Clone the Repository

Open your terminal and run:

```bash
git clone  https://github.com/himani2186/-Datheon_Machine_Learning_-_Data_Science_Internship..git
```

Navigate to the project directory:

```bash
cd Machine-Learning-Internship
```

## 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment.

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

## 3. Install Dependencies

Install the required Python libraries:

```bash
pip install -r requirements.txt
```

For Task 4, download the required NLTK resources:

```python
import nltk

nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('punkt')
```

## 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open the notebook corresponding to the task you want to execute.

**Note:** Keep each task's dataset in its corresponding project folder, or update the dataset path in the notebook. Some tasks may require additional libraries depending on the notebook implementation.

---

# System Architecture

The following diagram illustrates the common machine learning workflow followed across the four projects.

```mermaid
flowchart TD
    A[Dataset Collection] --> B[Data Loading]
    B --> C[Data Understanding and EDA]
    C --> D[Data Cleaning and Preprocessing]
    D --> E[Feature Engineering]
    E --> F[Train-Test Split]
    F --> G[Model Training]
    G --> H[Model Evaluation]
    H --> I{Performance Review}
    I -->|Needs Improvement| J[Model Tuning]
    J --> G
    I -->|Acceptable for Demonstration| K[Prediction]
    K --> L[Model Saving]
    L --> M[Final Documentation]
```

## Architecture Explanation

1. **Dataset Collection:** Obtain the dataset required for the machine learning problem.
2. **Data Loading:** Load the dataset using Pandas.
3. **Data Understanding and EDA:** Examine the dataset structure, data types, distributions, relationships, and patterns.
4. **Data Cleaning and Preprocessing:** Handle missing values, duplicates, categorical variables, and text data where applicable.
5. **Feature Engineering:** Transform raw data into useful numerical or textual features.
6. **Train-Test Split:** Divide the dataset into training and testing subsets to evaluate model performance.
7. **Model Training:** Train suitable machine learning algorithms using the training data.
8. **Model Evaluation:** Evaluate predictions using appropriate performance metrics.
9. **Model Tuning:** Improve model performance through parameter tuning or other techniques where applicable.
10. **Prediction:** Use the trained model to predict outcomes for new data.
11. **Model Saving:** Save trained models and preprocessing objects for future use.
12. **Documentation:** Record the methodology, results, limitations, and instructions.

---

# Task 1 – Iris Flower Classification

## 1. Project Overview

The Iris Flower Classification project implements a supervised multi-class classification pipeline to predict the species of an Iris flower based on its physical measurements.

The dataset contains 150 observations and five columns, including four numerical features and one target variable.

## 2. Dataset Description

**Dataset:** Iris Flower Dataset (`iris.txt`)

| Feature | Description |
|---|---|
| sepal_length | Length of the sepal |
| sepal_width | Width of the sepal |
| petal_length | Length of the petal |
| petal_width | Width of the petal |
| species | Target flower species |

The target contains three classes:
- Iris Setosa
- Iris Versicolor
- Iris Virginica

Each class contains 50 observations.

## 3. Implementation Workflow

1. Loaded the Iris dataset using Pandas.
2. Performed exploratory data analysis.
3. Visualized feature relationships using pair plots.
4. Separated independent features and the target variable.
5. Split the data into training and testing sets using an 80:20 ratio.
6. Applied StandardScaler for Logistic Regression.
7. Trained Logistic Regression and Decision Tree classifiers.
8. Evaluated the models using classification metrics and confusion matrices.
9. Visualized decision boundaries using petal length and petal width.

## 4. Machine Learning Algorithms

- Logistic Regression
- Decision Tree Classifier

## 5. Model Evaluation

Both models achieved approximately **93.33% accuracy** on the test dataset.

Evaluation techniques included:
- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Classification Report
- Confusion Matrix

## 6. Outcome

The project successfully demonstrates a complete multi-class classification workflow and the application of different classification algorithms to predict flower species.

---

# Task 2 – Real Estate Housing Price Prediction

## 1. Project Overview

The Housing Price Prediction project uses supervised machine learning regression techniques to estimate housing prices based on available housing-related features.

The project uses the California Housing dataset and explores different regression algorithms to understand how numerical features influence predicted house values.

## 2. Dataset

**Dataset:** California Housing Dataset

The dataset contains numerical housing-related features used to predict the target housing value.

## 3. Implementation Workflow

1. Loaded the California Housing dataset.
2. Inspected the dataset structure and statistical information.
3. Checked for missing values.
4. Performed exploratory data analysis.
5. Examined correlations between features using correlation analysis and heatmaps.
6. Prepared the feature matrix and target variable.
7. Split the dataset into training and testing sets using an 80:20 ratio.
8. Applied StandardScaler to standardize numerical features.
9. Trained multiple regression models.
10. Applied GridSearchCV for hyperparameter tuning.
11. Evaluated the models using regression performance metrics.
12. Visualized predictions and residuals.

## 4. Machine Learning Algorithms

- Linear Regression (Ordinary Least Squares)
- Ridge Regression
- Lasso Regression

## 5. Model Evaluation

The following evaluation metrics were used:

| Metric | Purpose |
|---|---|
| MAE | Measures average absolute prediction error |
| RMSE | Measures the square root of average squared prediction error |
| R² Score | Measures how much variance in the target is explained by the model |

Additional analysis included:
- Actual vs Predicted plots
- Residual plots
- Correlation heatmap
- Hyperparameter comparison

## 6. Outcome

The project demonstrates regression-based prediction, feature scaling, regularization, model comparison, and hyperparameter optimization for a real-world housing price estimation problem.

---

# Task 3 – Predictive Customer Churn Classifier

## 1. Project Overview

The Customer Churn Prediction project develops a machine learning classification system to identify customers who are likely to leave a telecom service.

Customer churn prediction helps businesses understand customer retention patterns and identify customers who may require additional engagement.

## 2. Dataset

**Dataset:** Telco Customer Churn Dataset

The dataset contains customer-related information, including service subscriptions, account details, contract information, and churn status.

The target variable represents whether a customer has discontinued the service.

## 3. Implementation Workflow

1. Loaded and inspected the telecom customer dataset.
2. Performed exploratory data analysis.
3. Identified missing values and examined feature distributions.
4. Cleaned the data and prepared numerical and categorical features.
5. Applied one-hot encoding to categorical variables.
6. Prepared the training and testing datasets.
7. Addressed class imbalance using SMOTE and class-weighting approaches.
8. Trained Random Forest and XGBoost classifiers.
9. Performed hyperparameter tuning.
10. Evaluated the models using classification metrics.
11. Examined feature importance.
12. Saved the trained models and preprocessing object using Joblib.

## 4. Machine Learning Algorithms

- Random Forest Classifier
- XGBoost Classifier

## 5. Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- Classification Report

### Recorded Model Results

| Model | Accuracy | Additional Metric |
|---|---:|---:|
| Tuned Random Forest | 74.84% | Recall: 78.61% |
| XGBoost | 79.39% | ROC-AUC: 0.8402 |

These are the recorded results from the project workflow.

## 6. Saved Model Files

The project saved the following artifacts:

- `random_forest_churn.pkl`
- `xgboost_churn.pkl`
- `preprocessor.pkl`

## 7. Outcome

The project demonstrates how machine learning can be used to identify customers at risk of churn. It also provides practical experience with class imbalance handling, ensemble learning, hyperparameter tuning, and feature importance analysis.

---

# Task 4 – NLP Sentiment Classification on Customer Reviews

## 1. Project Overview

The NLP Sentiment Classification project uses Natural Language Processing and machine learning to classify customer reviews into positive and negative sentiment categories.

The project converts unstructured text into numerical features using TF-IDF and trains two classification algorithms to predict sentiment.

## 2. Dataset

**Dataset:** `sentiment_reviews.csv`

The supplied dataset contains 10 reviews and three columns.

| Column | Description |
|---|---|
| review_id | Unique review identifier |
| review_text | Customer review text |
| sentiment | Sentiment label |

The original dataset contains:
- 5 Positive reviews
- 4 Negative reviews
- 1 Neutral review

For binary classification, neutral reviews were excluded.

## 3. Text Preprocessing

The following preprocessing operations were performed:

1. Converted text to lowercase.
2. Removed HTML tags.
3. Removed URLs.
4. Removed punctuation and special characters.
5. Removed common stopwords while preserving important negative words such as `not`, `no`, and `nor`.
6. Tokenized the text.
7. Applied lemmatization to normalize words.

These steps help reduce unnecessary variations in text and prepare reviews for feature extraction.

## 4. Feature Extraction – TF-IDF

The Term Frequency–Inverse Document Frequency (TF-IDF) technique was used to convert text reviews into numerical feature vectors.

The vectorizer was configured with:
- Maximum features: 5000
- N-gram range: (1, 2)

The vectorizer was fitted on the training data and then used to transform the testing data.

## 5. Implementation Workflow

1. Loaded the customer review dataset.
2. Inspected the dataset and sentiment distribution.
3. Performed exploratory data analysis.
4. Analyzed review lengths and word counts.
5. Cleaned and preprocessed the review text.
6. Applied tokenization and lemmatization.
7. Removed neutral reviews for binary classification.
8. Split the data into training and testing sets using an 80:20 stratified split.
9. Applied TF-IDF feature extraction.
10. Trained Multinomial Naive Bayes and Logistic Regression.
11. Evaluated both models using accuracy, precision, recall, F1-score, and confusion matrices.
12. Implemented sample sentiment prediction.
13. Saved trained models and the TF-IDF vectorizer using Joblib.

## 6. Machine Learning Algorithms

### Multinomial Naive Bayes

A probabilistic classification algorithm commonly used for text classification. It estimates the probability of a sentiment class based on the words present in a review.

### Logistic Regression

A supervised classification algorithm that estimates the probability of a review belonging to a particular sentiment class.

## 7. Model Evaluation

Both models were evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

### Recorded Results

| Model | Test Accuracy |
|---|---:|
| Multinomial Naive Bayes | 50% |
| Logistic Regression | 50% |

**Important limitation:** The dataset contains only 10 reviews, with 9 reviews remaining after removing the neutral class. The test set therefore contains only two reviews. The 50% accuracy result is not a reliable measure of real-world model performance. A larger labelled dataset is required for meaningful evaluation.

## 8. Saved Model Files

- `naive_bayes_model.pkl`
- `logistic_regression_model.pkl`
- `tfidf_vectorizer.pkl`

---

# Overall Learning Outcomes

Through these four projects, I gained practical experience in:

- Understanding and preparing real-world datasets.
- Performing exploratory data analysis.
- Handling missing values and categorical variables.
- Applying feature scaling and feature engineering.
- Implementing classification and regression algorithms.
- Working with ensemble learning techniques.
- Handling imbalanced datasets using SMOTE.
- Applying hyperparameter tuning with GridSearchCV.
- Understanding Natural Language Processing.
- Converting text into numerical representations using TF-IDF.
- Evaluating models using suitable performance metrics.
- Saving and loading trained machine learning models.
- Organizing and documenting end-to-end machine learning projects.

# Repository Structure

```text
Machine-Learning-Internship/
│
├── Task-1-Iris-Classification/
│   ├── iris.txt
│   └── Iris_Classification.ipynb
│
├── Task-2-Housing-Price-Prediction/
│   ├── housing.txt
│   └── ML_Housing_Price_Prediction_Task2.ipynb
│
├── Task-3-Customer-Churn-Prediction/
│   ├── dataset.csv
│   ├── Customer_Churn_Prediction.ipynb
│   ├── random_forest_churn.pkl
│   ├── xgboost_churn.pkl
│   └── preprocessor.pkl
│
├── Task-4-NLP-Sentiment-Classification/
│   ├── sentiment_reviews.csv
│   ├── NLP_Sentiment_Classification.ipynb
│   ├── naive_bayes_model.pkl
│   ├── logistic_regression_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── requirements.txt
└── README.md
```


# Conclusion

These four machine learning projects provided practical exposure to different areas of Artificial Intelligence and Machine Learning, including multi-class classification, regression, customer churn prediction, and Natural Language Processing.

Each project followed an end-to-end workflow involving data exploration, preprocessing, model development, evaluation, and documentation.

The portfolio represents my continuous learning and practical implementation of machine learning concepts using Python and its data science ecosystem.

---

**Author:** Himani Nimje  
**Field:** Machine Learning | Artificial Intelligence | Data Science  
**Repository:**  https://github.com/himani2186/-Datheon_Machine_Learning_-_Data_Science_Internship..git
