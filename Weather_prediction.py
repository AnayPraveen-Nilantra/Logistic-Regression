"""
Weather Prediction using Logistic Regression
==============================================
This script implements Logistic Regression to predict whether it will rain or not.
Dataset: Rain in Australia (available on Kaggle)
https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package

Features:
- Data preprocessing and feature engineering
- Logistic Regression model training
- Sigmoid function visualization
- Training & Validation loss curves
- Accuracy metrics and confusion matrix
- Feature importance analysis

REAL DATASET VERSION - weatherAUS.csv
"""

# ============================================================================
# IMPORT REQUIRED LIBRARIES
# ============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, 
                             classification_report, roc_curve, auc, log_loss)
import warnings
import os
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# ============================================================================
# STEP 1: DATA LOADING AND EXPLORATION
# ============================================================================
print("=" * 70)
print("WEATHER PREDICTION - LOGISTIC REGRESSION (REAL DATASET)")
print("=" * 70)

# Load the actual dataset
print("\n[INFO] Loading weatherAUS.csv...")
df = pd.read_csv('weatherAUS.csv')

print(f"\n[INFO] Dataset loaded successfully!")
print(f"        Shape: {df.shape}")
print(f"        Features: {df.shape[1]} columns")
print(f"        Observations: {df.shape[0]} rows")

print(f"\n[INFO] Column names:")
print(df.columns.tolist())

print(f"\n[INFO] First few rows:")
print(df.head())

print(f"\n[INFO] Target distribution (before preprocessing):")
print(df['RainTomorrow'].value_counts())
print(f"        Class balance: {df['RainTomorrow'].value_counts(normalize=True)}")

# ============================================================================
# STEP 2: DATA PREPROCESSING
# ============================================================================
print("\n" + "=" * 70)
print("DATA PREPROCESSING")
print("=" * 70)

# Check for missing values
print(f"\n[INFO] Missing values per column:")
missing_info = df.isnull().sum()
missing_percent = (df.isnull().sum() / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing_Count': missing_info,
    'Percentage': missing_percent
})
print(missing_df[missing_df['Missing_Count'] > 0].sort_values('Percentage', ascending=False))

# Select numerical features that are commonly used for rain prediction
# Based on research, these are the most predictive features with reasonable data availability
selected_features = [
    'MinTemp', 'MaxTemp', 'Rainfall', 
    'Humidity9am', 'Humidity3pm',
    'Pressure9am', 'Pressure3pm',
    'Cloud9am', 'Cloud3pm',
    'Temp9am', 'Temp3pm',
    'WindSpeed9am', 'WindSpeed3pm'
]

print(f"\n[INFO] Selected features for modeling:")
for i, feature in enumerate(selected_features, 1):
    print(f"        {i}. {feature}")

# Create a subset with selected features and target
df_subset = df[selected_features + ['RainTomorrow']].copy()

# Handle target variable - convert to binary (1 for Yes, 0 for No)
print(f"\n[INFO] Converting target variable to binary...")
df_subset = df_subset[df_subset['RainTomorrow'].notna()]
df_subset['RainTomorrow'] = (df_subset['RainTomorrow'] == 'Yes').astype(int)

print(f"\n[INFO] Target distribution (after conversion):")
print(df_subset['RainTomorrow'].value_counts())
print(f"        Rain days: {df_subset['RainTomorrow'].sum()} ({df_subset['RainTomorrow'].mean()*100:.2f}%)")
print(f"        No rain days: {(df_subset['RainTomorrow']==0).sum()} ({(1-df_subset['RainTomorrow'].mean())*100:.2f}%)")

# Handle missing values - drop rows with missing values in critical features
print(f"\n[INFO] Handling missing values...")
print(f"        Rows before: {len(df_subset)}")

# For this implementation, we'll use listwise deletion for simplicity
# In production, consider more sophisticated imputation methods
df_clean = df_subset.dropna()

print(f"        Rows after: {len(df_clean)}")
print(f"        Rows removed: {len(df_subset) - len(df_clean)}")

# Separate features and target
X = df_clean.drop('RainTomorrow', axis=1)
y = df_clean['RainTomorrow']

print(f"\n[INFO] Final dataset:")
print(f"        Features shape: {X.shape}")
print(f"        Target shape: {y.shape}")
print(f"        Features: {list(X.columns)}")

# Split data into train, validation, and test sets
# First split: 80% train+val, 20% test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Second split: 75% train, 25% validation (of the 80%)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)

print(f"\n[INFO] Data split completed:")
print(f"        Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
print(f"        Validation set: {X_val.shape[0]} samples ({X_val.shape[0]/len(X)*100:.1f}%)")
print(f"        Test set: {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")

# Feature Scaling (Important for Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

print(f"\n[INFO] Feature scaling completed using StandardScaler")
print(f"        Mean: ~0, Std: ~1 for all features")

# ============================================================================
# STEP 3: MODEL TRAINING WITH LOSS TRACKING
# ============================================================================
print("\n" + "=" * 70)
print("MODEL TRAINING")
print("=" * 70)

# Create Logistic Regression model
max_iter = 1000
C_value = 1.0  # Inverse of regularization strength

model = LogisticRegression(
    max_iter=max_iter,
    random_state=42,
    C=C_value,
    solver='lbfgs',
    verbose=0
)

# Train the model
print(f"\n[INFO] Training Logistic Regression model...")
print(f"        Max iterations: {max_iter}")
print(f"        Regularization parameter (C): {C_value}")
print(f"        Solver: lbfgs")

model.fit(X_train_scaled, y_train)

print(f"\n[INFO] Model training completed!")
print(f"        Iterations used: {model.n_iter_[0]}")

# ============================================================================
# STEP 4: MODEL EVALUATION
# ============================================================================
print("\n" + "=" * 70)
print("MODEL EVALUATION")
print("=" * 70)

# Make predictions
y_train_pred = model.predict(X_train_scaled)
y_val_pred = model.predict(X_val_scaled)
y_test_pred = model.predict(X_test_scaled)

# Get prediction probabilities
y_train_proba = model.predict_proba(X_train_scaled)[:, 1]
y_val_proba = model.predict_proba(X_val_scaled)[:, 1]
y_test_proba = model.predict_proba(X_test_scaled)[:, 1]

# Calculate accuracies
train_accuracy = accuracy_score(y_train, y_train_pred)
val_accuracy = accuracy_score(y_val, y_val_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f"\n[RESULTS] Accuracy Scores:")
print(f"          Training Accuracy:   {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"          Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
print(f"          Test Accuracy:       {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# Calculate log loss
train_loss = log_loss(y_train, y_train_proba)
val_loss = log_loss(y_val, y_val_proba)
test_loss = log_loss(y_test, y_test_proba)

print(f"\n[RESULTS] Log Loss:")
print(f"          Training Loss:   {train_loss:.4f}")
print(f"          Validation Loss: {val_loss:.4f}")
print(f"          Test Loss:       {test_loss:.4f}")

# Confusion Matrix
print(f"\n[RESULTS] Confusion Matrix (Test Set):")
cm = confusion_matrix(y_test, y_test_pred)
print(cm)
print(f"          True Negatives:  {cm[0,0]}")
print(f"          False Positives: {cm[0,1]}")
print(f"          False Negatives: {cm[1,0]}")
print(f"          True Positives:  {cm[1,1]}")

# Classification Report
print(f"\n[RESULTS] Classification Report (Test Set):")
print(classification_report(y_test, y_test_pred, 
                          target_names=['No Rain', 'Rain']))

# Calculate ROC-AUC
fpr, tpr, _ = roc_curve(y_test, y_test_proba)
roc_auc = auc(fpr, tpr)
print(f"\n[RESULTS] ROC-AUC Score: {roc_auc:.4f}")

# ============================================================================
# STEP 5: VISUALIZATION
# ============================================================================
print("\n" + "=" * 70)
print("CREATING VISUALIZATIONS")
print("=" * 70)

# Create a figure with multiple subplots
fig = plt.figure(figsize=(16, 12))

# 1. SIGMOID FUNCTION
ax1 = plt.subplot(3, 3, 1)
z = np.linspace(-10, 10, 100)
sigmoid = 1 / (1 + np.exp(-z))

ax1.plot(z, sigmoid, 'b-', linewidth=2, label='Sigmoid Function')
ax1.axhline(y=0.5, color='r', linestyle='--', label='Decision Boundary (0.5)')
ax1.axvline(x=0, color='g', linestyle='--', alpha=0.5)
ax1.grid(True, alpha=0.3)
ax1.set_xlabel('z (Linear Combination)', fontsize=10)
ax1.set_ylabel('σ(z) - Probability', fontsize=10)
ax1.set_title('Sigmoid Activation Function', fontsize=12, fontweight='bold')
ax1.legend()

# 2. PREDICTION PROBABILITIES DISTRIBUTION
ax2 = plt.subplot(3, 3, 2)
ax2.hist(y_test_proba[y_test == 0], bins=30, alpha=0.6, label='No Rain', color='skyblue')
ax2.hist(y_test_proba[y_test == 1], bins=30, alpha=0.6, label='Rain', color='coral')
ax2.axvline(x=0.5, color='r', linestyle='--', linewidth=2, label='Threshold')
ax2.set_xlabel('Predicted Probability', fontsize=10)
ax2.set_ylabel('Frequency', fontsize=10)
ax2.set_title('Prediction Probability Distribution', fontsize=12, fontweight='bold')
ax2.legend()
ax2.grid(True, alpha=0.3)

# 3. ACCURACY COMPARISON
ax3 = plt.subplot(3, 3, 3)
accuracies = [train_accuracy, val_accuracy, test_accuracy]
labels = ['Training', 'Validation', 'Test']
colors = ['#2ecc71', '#3498db', '#e74c3c']
bars = ax3.bar(labels, accuracies, color=colors, alpha=0.8)
ax3.set_ylabel('Accuracy', fontsize=10)
ax3.set_title('Accuracy Across Datasets', fontsize=12, fontweight='bold')
ax3.set_ylim([0, 1])
ax3.grid(True, alpha=0.3, axis='y')

for bar, acc in zip(bars, accuracies):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height,
            f'{acc:.3f}',
            ha='center', va='bottom', fontsize=9, fontweight='bold')

# 4. CONFUSION MATRIX HEATMAP
ax4 = plt.subplot(3, 3, 4)
im = ax4.imshow(cm, interpolation='nearest', cmap='Blues')
ax4.figure.colorbar(im, ax=ax4)
ax4.set(xticks=np.arange(cm.shape[1]),
       yticks=np.arange(cm.shape[0]),
       xticklabels=['No Rain', 'Rain'],
       yticklabels=['No Rain', 'Rain'],
       title='Confusion Matrix',
       ylabel='True Label',
       xlabel='Predicted Label')

thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        ax4.text(j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=14, fontweight='bold')

# 5. ROC CURVE
ax5 = plt.subplot(3, 3, 5)
ax5.plot(fpr, tpr, color='darkorange', lw=2, 
         label=f'ROC Curve (AUC = {roc_auc:.3f})')
ax5.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
ax5.set_xlim([0.0, 1.0])
ax5.set_ylim([0.0, 1.05])
ax5.set_xlabel('False Positive Rate', fontsize=10)
ax5.set_ylabel('True Positive Rate', fontsize=10)
ax5.set_title('ROC Curve', fontsize=12, fontweight='bold')
ax5.legend(loc="lower right")
ax5.grid(True, alpha=0.3)

# 6. FEATURE IMPORTANCE (Coefficients)
ax6 = plt.subplot(3, 3, 6)
feature_names = X.columns
coefficients = model.coef_[0]
sorted_idx = np.argsort(np.abs(coefficients))[::-1]

ax6.barh(range(len(coefficients)), coefficients[sorted_idx], color='teal', alpha=0.8)
ax6.set_yticks(range(len(coefficients)))
ax6.set_yticklabels(feature_names[sorted_idx], fontsize=9)
ax6.set_xlabel('Coefficient Value', fontsize=10)
ax6.set_title('Feature Importance (Coefficients)', fontsize=12, fontweight='bold')
ax6.grid(True, alpha=0.3, axis='x')
ax6.axvline(x=0, color='black', linestyle='-', linewidth=0.5)

# 7. TRAINING PROGRESS SIMULATION
ax7 = plt.subplot(3, 3, 7)
iterations = [10, 20, 50, 100, 200, 500, 1000]
train_scores = []
val_scores = []

print(f"\n[INFO] Simulating training progress...")
for iter_val in iterations:
    temp_model = LogisticRegression(max_iter=iter_val, random_state=42, 
                                    C=C_value, solver='lbfgs', verbose=0)
    temp_model.fit(X_train_scaled, y_train)
    train_scores.append(temp_model.score(X_train_scaled, y_train))
    val_scores.append(temp_model.score(X_val_scaled, y_val))

ax7.plot(iterations, train_scores, 'o-', label='Training Accuracy', 
         linewidth=2, markersize=6, color='#2ecc71')
ax7.plot(iterations, val_scores, 's-', label='Validation Accuracy', 
         linewidth=2, markersize=6, color='#3498db')
ax7.set_xlabel('Number of Iterations', fontsize=10)
ax7.set_ylabel('Accuracy', fontsize=10)
ax7.set_title('Training Progress', fontsize=12, fontweight='bold')
ax7.legend()
ax7.grid(True, alpha=0.3)
ax7.set_xscale('log')

# 8. LOSS CURVES
ax8 = plt.subplot(3, 3, 8)
train_losses = []
val_losses = []

for iter_val in iterations:
    temp_model = LogisticRegression(max_iter=iter_val, random_state=42, 
                                    C=C_value, solver='lbfgs', verbose=0)
    temp_model.fit(X_train_scaled, y_train)
    
    train_proba = temp_model.predict_proba(X_train_scaled)
    val_proba = temp_model.predict_proba(X_val_scaled)
    
    train_losses.append(log_loss(y_train, train_proba))
    val_losses.append(log_loss(y_val, val_proba))

ax8.plot(iterations, train_losses, 'o-', label='Training Loss', 
         linewidth=2, markersize=6, color='#e74c3c')
ax8.plot(iterations, val_losses, 's-', label='Validation Loss', 
         linewidth=2, markersize=6, color='#f39c12')
ax8.set_xlabel('Number of Iterations', fontsize=10)
ax8.set_ylabel('Log Loss', fontsize=10)
ax8.set_title('Loss Curves', fontsize=12, fontweight='bold')
ax8.legend()
ax8.grid(True, alpha=0.3)
ax8.set_xscale('log')

# 9. PREDICTION EXAMPLES
ax9 = plt.subplot(3, 3, 9)
n_examples = 10
example_indices = np.random.choice(len(X_test), n_examples, replace=False)
example_true = y_test.iloc[example_indices].values
example_pred = y_test_proba[example_indices]

x_pos = np.arange(n_examples)
ax9.scatter(x_pos, example_pred, c=example_true, cmap='RdYlGn', 
           s=100, alpha=0.6, edgecolors='black', linewidth=1.5)
ax9.axhline(y=0.5, color='black', linestyle='--', linewidth=2, label='Threshold')
ax9.set_xlabel('Sample Index', fontsize=10)
ax9.set_ylabel('Predicted Probability', fontsize=10)
ax9.set_title('Sample Predictions', fontsize=12, fontweight='bold')
ax9.set_ylim([-0.1, 1.1])
ax9.legend()
ax9.grid(True, alpha=0.3)

from matplotlib.patches import Patch
legend_elements = [Patch(facecolor='red', alpha=0.6, label='No Rain (True)'),
                  Patch(facecolor='green', alpha=0.6, label='Rain (True)')]
ax9.legend(handles=legend_elements, loc='upper right', fontsize=8)

plt.tight_layout()

# Save to current directory
output_filename = 'weather_prediction_real_dataset.png'
plt.savefig(output_filename, dpi=300, bbox_inches='tight')
print(f"\n[INFO] Visualization saved as '{output_filename}'")
print(f"        Full path: {os.path.abspath(output_filename)}")

plt.show()

# ============================================================================
# STEP 6: MODEL DETAILS AND SUMMARY
# ============================================================================
print("\n" + "=" * 70)
print("MODEL SUMMARY")
print("=" * 70)

print(f"\n[MODEL] Logistic Regression Parameters:")
print(f"        Intercept: {model.intercept_[0]:.4f}")
print(f"\n[MODEL] Feature Coefficients (Top 5 by absolute value):")
coef_df = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': model.coef_[0],
    'Abs_Coefficient': np.abs(model.coef_[0])
}).sort_values('Abs_Coefficient', ascending=False)

print(coef_df.head(10).to_string(index=False))

print(f"\n[MODEL] Interpretation:")
print(f"        - Positive coefficients increase rain probability")
print(f"        - Negative coefficients decrease rain probability")
print(f"        - Larger absolute values indicate stronger influence")

print("\n" + "=" * 70)
print("EXECUTION COMPLETED SUCCESSFULLY!")
print("=" * 70)
print(f"\n✅ Real dataset used: weatherAUS.csv")
print(f"✅ Total samples processed: {len(df_clean)}")
print(f"✅ Test accuracy: {test_accuracy*100:.2f}%")
print(f"✅ Output saved to: {os.path.abspath(output_filename)}")
