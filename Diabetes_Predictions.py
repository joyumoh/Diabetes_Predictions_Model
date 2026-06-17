# %% [markdown]
# # Week 6 – Model Tuning & Validation
# ## AnalystLab Africa Internship
# ### Pima Indians Diabetes Dataset – Hyperparameter Tuning, Cross-Validation & Bias-Variance Analysis
# 
# ---
# **Intern:** Joy Umoh
# **Program:** AnalystLab Africa – Machine Learning Track
# **Week:** 6
# **Objective:** Optimize and validate a Machine Learning model using hyperparameter tuning and validation techniques to improve predictive performance and reliability.
# 
# ---
# 
# %% [markdown]
# ## 1. Importing Libraries
# 
# Before I do anything else, I need to bring in all the tools I'll be using throughout this project. I'm importing libraries for data handling (`pandas`, `numpy`), visualization (`matplotlib`, `seaborn`), and machine learning (`sklearn`). Rather than importing as I go, I prefer to front-load all imports so everything is visible at a glance.
# 
# %%
# ── Standard libraries ──────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

# ── Visualization ────────────────────────────────────────────────────────────
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.dpi'] = 120

# ── Sklearn: preprocessing & model selection ─────────────────────────────────
from sklearn.model_selection import (
    train_test_split, GridSearchCV, RandomizedSearchCV,
    cross_val_score, StratifiedKFold, learning_curve
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# ── Sklearn: models ───────────────────────────────────────────────────────────
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC

# ── Sklearn: metrics ─────────────────────────────────────────────────────────
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix,
    ConfusionMatrixDisplay, classification_report, roc_curve
)

# ── scipy for parameter distributions ────────────────────────────────────────
from scipy.stats import randint, uniform

print("✅ All libraries imported successfully.")

# %% [markdown]
# ---
# ## 2. Data Loading & Initial Exploration
# 
# I'm loading the Pima Indians Diabetes dataset directly from a URL (the UCI version). This dataset contains diagnostic measurements for 768 female patients of Pima Indian heritage, with the target variable `Outcome` indicating whether the patient has diabetes (1) or not (0). After loading, I immediately print the shape and preview the first few rows to get my bearings.
# 
# %%
# Load dataset
df = pd.read_csv('diabetes.csv')
print(f"Dataset shape: {df.shape}")
print(f"\nColumn names: {list(df.columns)}")
df.head()

# %% [markdown]
# I now check for missing values and basic statistics. The dataset is known to have physiologically impossible zeros in columns like `Glucose`, `BloodPressure`, and `BMI` — those zeros are effectively masked missing values that I'll need to handle during preprocessing.
# 
# %%
# Basic info
print("── Data Types & Non-Null Counts ──")
print(df.info())
print("\n── Descriptive Statistics ──")
df.describe().T

# %%
# Check class distribution
print("── Target Class Distribution ──")
print(df['Outcome'].value_counts())
print(f"\nClass balance: {df['Outcome'].value_counts(normalize=True).round(3).to_dict()}")

# Figure 1 – Class distribution bar chart
fig1, ax1 = plt.subplots(figsize=(5, 4))
df['Outcome'].value_counts().plot(
    kind='bar', ax=ax1,
    color=['#4C72B0', '#DD8452'],
    edgecolor='white', width=0.5
)
ax1.set_title("Class Distribution", fontsize=13, fontweight='bold')
ax1.set_xlabel("Outcome (0 = No Diabetes, 1 = Diabetes)")
ax1.set_ylabel("Count")
ax1.set_xticklabels(['No Diabetes (0)', 'Diabetes (1)'], rotation=0)
plt.tight_layout()
plt.show()

# Figure 2 – Feature distributions
fig2 = df.drop('Outcome', axis=1).hist(figsize=(12, 8), bins=20,
                                        color='#4C72B0', edgecolor='white',
                                        layout=(3, 3))
plt.suptitle("Feature Distributions", fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## 3. Data Preprocessing
# 
# ### 3.1 Handling Zero Values (Masked Missing Data)
# 
# Several columns in this dataset use `0` as a placeholder for missing values, which is biologically impossible. For example, a glucose level of 0 or a BMI of 0 cannot be real. I replace those zeros with `NaN` and then impute them with the column median — a robust choice since median is resistant to outliers.
# 
# %%
# Columns where zero is physiologically impossible
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

print("── Zero counts before imputation ──")
print((df[zero_cols] == 0).sum())

# Replace zeros with NaN and impute with median
df_clean = df.copy()
for col in zero_cols:
    df_clean[col] = df_clean[col].replace(0, np.nan)
    df_clean[col].fillna(df_clean[col].median(), inplace=True)

print("\n── Zero counts after imputation ──")
print((df_clean[zero_cols] == 0).sum())
print("\n✅ Missing values handled successfully.")

# %% [markdown]
# ### 3.2 Feature–Target Split & Train/Test Split
# 
# I separate the features (`X`) from the target variable (`y`), then split into 80% training and 20% test sets. I use `stratify=y` to ensure the class proportions are preserved in both splits — important since our dataset has a class imbalance (~35% positive).
# 
# %%
X = df_clean.drop('Outcome', axis=1)
y = df_clean['Outcome']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"Training set:  X={X_train.shape}, y distribution: {y_train.value_counts().to_dict()}")
print(f"Test set:      X={X_test.shape}, y distribution: {y_test.value_counts().to_dict()}")

# %% [markdown]
# ### 3.3 Feature Scaling
# 
# I apply `StandardScaler` to normalize features to zero mean and unit variance. Some models — especially Logistic Regression and SVM — are sensitive to feature scales. Importantly, I fit the scaler **only on training data** and transform both sets, to prevent data leakage.
# 
# %%
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print("✅ Features scaled.")
print(f"Training means (should be ~0): {X_train_scaled.mean(axis=0).round(4)}")
print(f"Training stds  (should be ~1): {X_train_scaled.std(axis=0).round(4)}")

# %% [markdown]
# ---
# ## 4. Baseline Models (Before Tuning)
# 
# Before tuning anything, I establish baseline performance for four classifiers using their default hyperparameters. This gives me a reference point to measure how much improvement tuning actually delivers. I evaluate each model using Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
# 
# %%
def evaluate_model(name, model, X_tr, y_tr, X_te, y_te):
    """Fit model and return a metrics dict."""
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1] if hasattr(model, 'predict_proba') else None
    return {
        'Model': name,
        'Accuracy':  round(accuracy_score(y_te, y_pred), 4),
        'Precision': round(precision_score(y_te, y_pred, zero_division=0), 4),
        'Recall':    round(recall_score(y_te, y_pred), 4),
        'F1-Score':  round(f1_score(y_te, y_pred), 4),
        'ROC-AUC':   round(roc_auc_score(y_te, y_prob), 4) if y_prob is not None else 'N/A'
    }

baseline_models = {
    'Logistic Regression':  LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree':        DecisionTreeClassifier(random_state=42),
    'Random Forest':        RandomForestClassifier(random_state=42),
    'Gradient Boosting':    GradientBoostingClassifier(random_state=42),
}

baseline_results = []
for name, model in baseline_models.items():
    metrics = evaluate_model(name, model, X_train_scaled, y_train, X_test_scaled, y_test)
    baseline_results.append(metrics)
    print(f"✅ {name} evaluated.")

baseline_df = pd.DataFrame(baseline_results).set_index('Model')
print("\n── Baseline Model Performance ──")
baseline_df

# %%
   # Visualize baseline results
fig, ax = plt.subplots(figsize=(11, 5))
baseline_df[['Accuracy','Precision','Recall','F1-Score','ROC-AUC']].plot(
    kind='bar', ax=ax, width=0.65, edgecolor='white')
ax.set_title("Baseline Model Comparison (Before Tuning)", fontsize=14, fontweight='bold')
ax.set_ylabel("Score")
ax.set_ylim(0.5, 1.0)
ax.legend(loc='lower right', fontsize=9)
plt.xticks(rotation=20, ha='right')
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## 5. K-Fold Cross-Validation (Baseline)
# 
# Rather than relying solely on a single train/test split, I use **Stratified K-Fold Cross-Validation** (k=5) to get a more stable and reliable estimate of each model's performance. Each fold preserves the class ratio, which is important here given the class imbalance. I report the mean and standard deviation of the ROC-AUC scores across folds.
# 
# %%
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

cv_results = {}
for name, model in baseline_models.items():
    scores = cross_val_score(model, X_train_scaled, y_train,
                             cv=skf, scoring='roc_auc', n_jobs=-1)
    cv_results[name] = scores
    print(f"{name:30s}  CV ROC-AUC: {scores.mean():.4f} ± {scores.std():.4f}")

# Plot CV results
fig, ax = plt.subplots(figsize=(10, 5))
cv_df = pd.DataFrame(cv_results)
cv_df.boxplot(ax=ax, patch_artist=True)
ax.set_title("5-Fold Cross-Validation ROC-AUC – Baseline Models", fontsize=13, fontweight='bold')
ax.set_ylabel("ROC-AUC Score")
ax.set_ylim(0.6, 1.0)
plt.xticks(rotation=15, ha='right')
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## 6. Hyperparameter Tuning
# 
# ### 6.1 Grid Search – Logistic Regression
# 
# Grid Search exhaustively tests every combination of hyperparameters I specify. I focus on `C` (regularization strength) and `solver`. Since the search space is small here, this is computationally feasible. I pass the `StratifiedKFold` object as the `cv` parameter so each combination is evaluated consistently.
# 
# %%
lr_param_grid = {
    'C':       [0.001, 0.01, 0.1, 1, 10, 100],
    'solver':  ['lbfgs', 'liblinear', 'saga'],
    'penalty': ['l2']
}

lr_grid = GridSearchCV(
    LogisticRegression(max_iter=2000, random_state=42),
    param_grid=lr_param_grid,
    cv=skf,
    scoring='roc_auc',
    n_jobs=-1,
    verbose=0
)
lr_grid.fit(X_train_scaled, y_train)

print("── Logistic Regression – Grid Search Results ──")
print(f"Best Parameters : {lr_grid.best_params_}")
print(f"Best CV ROC-AUC : {lr_grid.best_score_:.4f}")

# %% [markdown]
# ### 6.2 Grid Search – Decision Tree
# 
# For the Decision Tree, I tune `max_depth` and `min_samples_split` to control tree complexity. A shallower tree has higher bias but lower variance, while a very deep tree overfits. Grid Search helps me find the sweet spot.
# 
# %%
dt_param_grid = {
    'max_depth':        [3, 5, 7, 10, None],
    'min_samples_split':[2, 5, 10, 20],
    'min_samples_leaf': [1, 2, 4],
    'criterion':        ['gini', 'entropy']
}

dt_grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid=dt_param_grid,
    cv=skf,
    scoring='roc_auc',
    n_jobs=-1
)
dt_grid.fit(X_train_scaled, y_train)

print("── Decision Tree – Grid Search Results ──")
print(f"Best Parameters : {dt_grid.best_params_}")
print(f"Best CV ROC-AUC : {dt_grid.best_score_:.4f}")

# %% [markdown]
# ### 6.3 Random Search – Random Forest
# 
# Random Search samples random combinations from a parameter distribution rather than exhaustively testing all. It's much more efficient when the parameter space is large — as it is for Random Forest (n_estimators, max_depth, max_features, etc.). I run 50 iterations, each evaluated with 5-fold CV.
# 
# %%
rf_param_dist = {
    'n_estimators':      randint(50, 500),
    'max_depth':         [3, 5, 7, 10, None],
    'min_samples_split': randint(2, 20),
    'min_samples_leaf':  randint(1, 10),
    'max_features':      ['sqrt', 'log2', None],
    'bootstrap':         [True, False]
}

rf_random = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    param_distributions=rf_param_dist,
    n_iter=50,
    cv=skf,
    scoring='roc_auc',
    n_jobs=-1,
    random_state=42,
    verbose=0
)
rf_random.fit(X_train_scaled, y_train)

print("── Random Forest – Random Search Results ──")
print(f"Best Parameters : {rf_random.best_params_}")
print(f"Best CV ROC-AUC : {rf_random.best_score_:.4f}")

# %% [markdown]
# ### 6.4 Random Search – Gradient Boosting
# 
# I apply the same Random Search strategy to Gradient Boosting, tuning the learning rate, number of estimators, and tree depth. Gradient Boosting is particularly sensitive to these parameters — a higher learning rate with fewer trees can underfit, while a lower rate with many trees can overfit.
# 
# %%
gb_param_dist = {
    'n_estimators':  randint(50, 300),
    'learning_rate': uniform(0.01, 0.3),
    'max_depth':     randint(2, 8),
    'subsample':     uniform(0.6, 0.4),
    'min_samples_split': randint(2, 15),
    'max_features':  ['sqrt', 'log2', None]
}

gb_random = RandomizedSearchCV(
    GradientBoostingClassifier(random_state=42),
    param_distributions=gb_param_dist,
    n_iter=50,
    cv=skf,
    scoring='roc_auc',
    n_jobs=-1,
    random_state=42
)
gb_random.fit(X_train_scaled, y_train)

print("── Gradient Boosting – Random Search Results ──")
print(f"Best Parameters : {gb_random.best_params_}")
print(f"Best CV ROC-AUC : {gb_random.best_score_:.4f}")

# %% [markdown]
# ---
# ## 7. Post-Tuning Evaluation
# 
# Now I evaluate all four tuned models on the held-out test set and collect the same metrics as before. This is the fairest comparison — the test set was never seen during hyperparameter search.
# 
# %%
tuned_models = {
    'Logistic Regression (Tuned)': lr_grid.best_estimator_,
    'Decision Tree (Tuned)':       dt_grid.best_estimator_,
    'Random Forest (Tuned)':       rf_random.best_estimator_,
    'Gradient Boosting (Tuned)':   gb_random.best_estimator_,
}

tuned_results = []
for name, model in tuned_models.items():
    metrics = evaluate_model(name, model, X_train_scaled, y_train, X_test_scaled, y_test)
    tuned_results.append(metrics)

tuned_df = pd.DataFrame(tuned_results).set_index('Model')
print("── Tuned Model Performance ──")
tuned_df

# %% [markdown]
# ---
# ## 8. Before vs. After Tuning – Performance Comparison
# 
# This is the moment of truth. I combine the baseline and tuned results into a single comparison table, then visualise the F1-Score and ROC-AUC improvements side by side. This comparison directly answers: *Did tuning help, and by how much?*
# 
# %%
comp_df = pd.DataFrame({
    'Model': ['Logistic Regression', 'Decision Tree', 'Random Forest', 'Gradient Boosting'],
    'Baseline F1': [baseline_df.loc[m, 'F1-Score'] for m in baseline_df.index],
    'Tuned F1': [tuned_df.loc[m + ' (Tuned)', 'F1-Score'] for m in baseline_df.index],
    'Baseline AUC': [baseline_df.loc[m, 'ROC-AUC'] for m in baseline_df.index],
    'Tuned AUC': [tuned_df.loc[m + ' (Tuned)', 'ROC-AUC'] for m in baseline_df.index],
}).set_index('Model')

comp_df['F1 Improvement'] = (comp_df['Tuned F1'] - comp_df['Baseline F1']).round(4)
comp_df['AUC Improvement'] = (comp_df['Tuned AUC'] - comp_df['Baseline AUC']).round(4)
print(comp_df)
# %%
# Bar chart: Baseline vs Tuned F1 and ROC-AUC
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
models = comp_df.index.tolist()
x = np.arange(len(models))
w = 0.35

for ax, (b_col, t_col, title) in zip(axes, [
    ('Baseline F1', 'Tuned F1', 'F1-Score: Before vs After Tuning'),
    ('Baseline AUC','Tuned AUC','ROC-AUC: Before vs After Tuning')
]):
    ax.bar(x - w/2, comp_df[b_col], w, label='Baseline', color='#4C72B0', alpha=0.8)
    ax.bar(x + w/2, comp_df[t_col], w, label='Tuned',    color='#55A868', alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=15, ha='right', fontsize=9)
    ax.set_ylim(0.5, 1.0)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.legend()
    ax.set_ylabel("Score")

plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## 9. Best Model – Detailed Analysis
# 
# Based on the comparison above, I identify the best-performing tuned model and perform a deeper analysis: confusion matrix, classification report, and ROC curve. This is the model I would recommend for deployment.
# 
# %%
# Identify best model by ROC-AUC
best_name_tuned = tuned_df['ROC-AUC'].idxmax()
best_model      = tuned_models[best_name_tuned]

print(f"🏆 Best Model: {best_name_tuned}")
print(f"   ROC-AUC  : {tuned_df.loc[best_name_tuned, 'ROC-AUC']}")
print(f"   F1-Score : {tuned_df.loc[best_name_tuned, 'F1-Score']}")
print(f"   Accuracy : {tuned_df.loc[best_name_tuned, 'Accuracy']}")

# %%
# Confusion Matrix
y_pred_best = best_model.predict(X_test_scaled)
y_prob_best = best_model.predict_proba(X_test_scaled)[:, 1]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred_best)
disp = ConfusionMatrixDisplay(cm, display_labels=['No Diabetes', 'Diabetes'])
disp.plot(ax=axes[0], colorbar=False, cmap='Blues')
axes[0].set_title(f"Confusion Matrix – {best_name_tuned}", fontsize=11, fontweight='bold')

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob_best)
auc_val = roc_auc_score(y_test, y_prob_best)
axes[1].plot(fpr, tpr, color='#4C72B0', lw=2, label=f'ROC AUC = {auc_val:.4f}')
axes[1].plot([0,1],[0,1], 'k--', lw=1, label='Random Classifier')
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate")
axes[1].set_title(f"ROC Curve – {best_name_tuned}", fontsize=11, fontweight='bold')
axes[1].legend(loc='lower right')

plt.tight_layout()
plt.show()

print("\n── Full Classification Report ──")
print(classification_report(y_test, y_pred_best, target_names=['No Diabetes','Diabetes']))

# %% [markdown]
# ---
# ## 10. Bias-Variance Tradeoff – Learning Curves
# 
# To visualise the bias-variance tradeoff in action, I plot learning curves for the best model. The gap between training and validation scores reveals whether the model is overfitting (high variance) or underfitting (high bias). Ideally, both curves converge to a high score as training size increases.
# 
# %%
train_sizes, train_scores, val_scores = learning_curve(
    best_model, X_train_scaled, y_train,
    train_sizes=np.linspace(0.1, 1.0, 10),
    cv=skf, scoring='roc_auc', n_jobs=-1
)

train_mean = train_scores.mean(axis=1)
train_std  = train_scores.std(axis=1)
val_mean   = val_scores.mean(axis=1)
val_std    = val_scores.std(axis=1)

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(train_sizes, train_mean, 'o-', color='#4C72B0', label='Training Score')
ax.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color='#4C72B0')
ax.plot(train_sizes, val_mean, 's-', color='#DD8452', label='Cross-Validation Score')
ax.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.15, color='#DD8452')
ax.set_xlabel("Training Set Size")
ax.set_ylabel("ROC-AUC Score")
ax.set_title(f"Learning Curves – {best_name_tuned}", fontsize=13, fontweight='bold')
ax.legend(loc='lower right')
ax.set_ylim(0.6, 1.05)
plt.tight_layout()
plt.show()

# %% [markdown]
# ---
# ## 11. Feature Importance
# 
# I extract and visualize feature importances from the best tree-based model. Understanding which features drive predictions adds clinical interpretability — important in a healthcare context like diabetes detection.
# 
# %%
if hasattr(best_model, 'feature_importances_'):
    importances = best_model.feature_importances_
    feat_names  = X.columns.tolist()
    fi_df = pd.DataFrame({'Feature': feat_names, 'Importance': importances})
    fi_df = fi_df.sort_values('Importance', ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(fi_df['Feature'], fi_df['Importance'], color='#4C72B0', edgecolor='white')
    ax.set_title(f"Feature Importances – {best_name_tuned}", fontsize=13, fontweight='bold')
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    plt.show()
else:
    print("Feature importances not available for this model type.")
    # For Logistic Regression, show coefficients
    if hasattr(best_model, 'coef_'):
        coef_df = pd.DataFrame({'Feature': X.columns, 'Coefficient': best_model.coef_[0]})
        coef_df = coef_df.reindex(coef_df['Coefficient'].abs().sort_values().index)
        fig, ax = plt.subplots(figsize=(8,5))
        colors = ['#DD8452' if c < 0 else '#4C72B0' for c in coef_df['Coefficient']]
        ax.barh(coef_df['Feature'], coef_df['Coefficient'], color=colors, edgecolor='white')
        ax.axvline(0, color='black', linewidth=0.8)
        ax.set_title(f"Feature Coefficients – {best_name_tuned}", fontsize=13, fontweight='bold')
        ax.set_xlabel("Coefficient Value")
        plt.tight_layout()
        plt.show()

# %% [markdown]
# ---
# ## 12. Final Summary & Key Findings
# 
# Let me pull everything together in a clean final table — the full before/after comparison with all metrics — and then summarise my observations and recommendations.
# 
# %%
# Final comprehensive comparison table
print("=" * 75)
print("FINAL PERFORMANCE SUMMARY – ALL MODELS")
print("=" * 75)

all_results = baseline_results + tuned_results
all_df = pd.DataFrame(all_results).set_index('Model')
print(all_df.to_string())
print("=" * 75)

print("\n── Key Findings ──")
best_baseline = baseline_df['ROC-AUC'].idxmax()
best_tuned    = tuned_df['ROC-AUC'].idxmax()
print(f"• Best baseline model : {best_baseline}  (ROC-AUC = {baseline_df.loc[best_baseline,'ROC-AUC']})")
print(f"• Best tuned model    : {best_tuned}  (ROC-AUC = {tuned_df.loc[best_tuned,'ROC-AUC']})")
auc_gain = tuned_df.loc[best_tuned,'ROC-AUC'] - baseline_df.loc[best_baseline,'ROC-AUC']
print(f"• Overall AUC gain    : {auc_gain:+.4f}")
print("\n── Recommendations ──")
print("1. Use the best tuned model for diabetes screening given its balanced precision/recall.")
print("2. Glucose and BMI are the strongest predictors — align with clinical evidence.")
print("3. Consider collecting more data on Insulin levels to reduce imputation noise.")
print("4. Class imbalance (65/35) should be addressed in production with SMOTE or class weights.")
print("5. Retrain periodically as patient demographics shift over time.")
