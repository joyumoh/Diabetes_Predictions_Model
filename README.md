# Diabetes Prediction Model
A machine learning project that predicts diabetes using the Pima Indians Diabetes Dataset. The project applies data preprocessing, model evaluation, cross-validation, hyperparameter tuning, and bias-variance analysis to identify the most reliable predictive model.

---

## 📋 Table of Contents

* [Project Overview](#-project-overview)
* [Project Structure](#-project-structure)
* [Dataset Information](#-dataset-information)
* [Setup Instructions](#-setup-instructions)
* [How to Run](#-how-to-run)
* [Machine Learning Workflow](#-machine-learning-workflow)
* [Key Features & Visualizations](#-key-features--visualizations)

---

## 🔍 Project Overview

This repository demonstrates an end-to-end machine learning workflow for diabetes prediction. The project begins with data cleaning and exploratory analysis, followed by model training, cross-validation, hyperparameter optimization, and comprehensive performance evaluation.

The objective is to improve predictive accuracy and model reliability while understanding the impact of tuning and validation techniques on model performance.

---

## 📁 Project Structure

The repository contains the following core files:

* **`Diabetes_Predictions.ipynb`**: Complete notebook containing preprocessing, model training, tuning, validation, and analysis.
* **`diabetes.csv`**: Dataset containing patient medical measurements and diabetes outcomes.
* **`README.md`**: Project documentation and usage guide.
* **`requirements.txt`**: List of required Python libraries.

---

## 📊 Dataset Information

The project uses the **Pima Indians Diabetes Dataset**, which contains medical diagnostic measurements collected from female patients.

### Features

1. Pregnancies
2. Glucose
3. Blood Pressure
4. Skin Thickness
5. Insulin
6. BMI
7. Diabetes Pedigree Function
8. Age

### Target Variable

* **Outcome**

  * `0` = No Diabetes
  * `1` = Diabetes

### Dataset Size

* 768 observations
* 8 predictor variables
* 1 target variable

---

## 🛠️ Setup Instructions

### 1. Clone the Repository

```bash
git clone https://github.com/joyumoh/Diabetes_Prediction_Model
```


### 2. Create and Activate a Virtual Environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS/Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🚀 How to Run

### Launch the Jupyter Notebook

```bash
jupyter notebook
```

Open:

```text
Diabetes_Predictions.ipynb
```

### Run as a Python Script

```bash
python Diabetes_Predictions.py
```

---

## 🤖 Machine Learning Workflow

### 1. Data Exploration

* Load dataset
* Inspect structure and statistics
* Analyze class distribution
* Visualize feature distributions

### 2. Data Preprocessing

* Replace physiologically impossible zero values
* Median imputation for missing values
* Train-test split (80/20)
* Feature scaling using StandardScaler

### 3. Baseline Model Training

Models evaluated:

* Logistic Regression
* Decision Tree
* Random Forest
* Gradient Boosting

### 4. Cross-Validation

* Stratified 5-Fold Cross-Validation
* ROC-AUC used as primary evaluation metric

### 5. Hyperparameter Tuning

#### Grid Search

* Logistic Regression
* Decision Tree

#### Random Search

* Random Forest
* Gradient Boosting

### 6. Model Evaluation

Metrics used:

* Accuracy
* Precision
* Recall
* F1-Score
* ROC-AUC

### 7. Advanced Analysis

* Confusion Matrix
* Classification Report
* ROC Curve
* Learning Curves
* Feature Importance Analysis

---

## 📈 Key Features & Visualizations

* **Class Distribution Analysis** – Understands diabetes prevalence in the dataset.
* **Feature Distribution Plots** – Visualizes patterns and potential outliers.
* **Baseline Model Comparison** – Compares multiple classifiers before tuning.
* **Cross-Validation Analysis** – Evaluates model stability across folds.
* **Hyperparameter Optimization** – Improves model performance using Grid Search and Random Search.
* **ROC Curve Visualization** – Measures classification effectiveness.
* **Bias-Variance Analysis** – Uses learning curves to diagnose underfitting and overfitting.
* **Feature Importance Ranking** – Identifies the strongest predictors of diabetes.

---

## 📦 Required Libraries

```text
pandas
numpy
matplotlib
seaborn
scikit-learn
scipy
```

Install all dependencies using:

```bash
pip install -r requirements.txt
```

---

## 🎯 Project Outcomes

This project demonstrates:

* Data cleaning and preprocessing techniques
* Reliable model validation practices
* Hyperparameter tuning strategies
* Performance comparison across multiple models
* Interpretation of machine learning results in a healthcare context
* Bias-variance tradeoff analysis for model improvement

---

## 🚀 Future Improvements

* Implement SMOTE for handling class imbalance.
* Evaluate additional ensemble models such as XGBoost and LightGBM.
* Deploy the best-performing model as a web application.
* Build an automated machine learning pipeline for retraining and monitoring.

---

## 👨‍💻 Author

**Joy Umoh**

AnalystLab Africa Internship – Machine Learning Track

**Week 6: Model Tuning & Validation**
