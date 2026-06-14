import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler
import os

# Try to import XGBoost, with a graceful fallback if it's not installed
try:
    import xgboost as xgb
    xgboost_available = True
except ImportError:
    print("XGBoost not installed. Installing it now...")
    import subprocess
    subprocess.check_call(["pip", "install", "xgboost"])
    import xgboost as xgb
    xgboost_available = True

# Create directory for model results
results_dir = "model_results"
if not os.path.exists(results_dir):
    os.makedirs(results_dir)

print("Starting model training process...")

# Step 1: Load the selected features dataset
print("Loading the selected features dataset...")
try:
    # Try to load the dataset with selected features first
    df = pd.read_csv("sba_loans_selected_features.csv")
    print(f"Using selected features dataset with shape: {df.shape}")
    feature_selection = True
except FileNotFoundError:
    # If not found, load the preprocessed dataset
    print("Selected features dataset not found, loading the preprocessed dataset...")
    df = pd.read_csv("sba_loans_preprocessed.csv")
    print(f"Using preprocessed dataset with shape: {df.shape}")
    feature_selection = False

# Step 2: Split features and target
print("\nSplitting features and target...")
X = df.drop('Default', axis=1)
y = df['Default']

# Handle non-numeric features for logistic regression
print("Preparing data for modeling...")
if not feature_selection:  # Only need to handle categorical features if using full dataset
    # Get numeric features only
    X = X.select_dtypes(include=['number'])
    print(f"Using only numeric features. Shape: {X.shape}")

# Step 3: Split the data into training and testing sets (80% train, 20% test)
print("\nSplitting data into training (80%) and testing (20%) sets...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Training set shape: {X_train.shape}")
print(f"Testing set shape: {X_test.shape}")
print(f"Default rate in training set: {y_train.mean():.4f}")
print(f"Default rate in testing set: {y_test.mean():.4f}")

# Step 4: Scale the features
print("\nScaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create dictionary to store model performance
model_performance = {}

#################################
# LOGISTIC REGRESSION MODEL
#################################

print("\n" + "="*50)
print("LOGISTIC REGRESSION MODEL")
print("="*50)

# Step 5: Train the Logistic Regression model
print("\nTraining Logistic Regression model...")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_scaled, y_train)

# Step 6: Make predictions
print("\nMaking predictions...")
lr_y_pred = lr_model.predict(X_test_scaled)
lr_y_pred_prob = lr_model.predict_proba(X_test_scaled)[:, 1]  # Probabilities for positive class

# Step 7: Evaluate the model
print("\nEvaluating model performance...")
lr_accuracy = accuracy_score(y_test, lr_y_pred)
print(f"Accuracy: {lr_accuracy:.4f}")

# Classification report
print("\nClassification Report:")
lr_report = classification_report(y_test, lr_y_pred)
print(lr_report)

# Confusion Matrix
print("\nCreating confusion matrix...")
plt.figure(figsize=(8, 6))
lr_cm = confusion_matrix(y_test, lr_y_pred)
sns.heatmap(lr_cm, annot=True, fmt='d', cmap='Blues')
plt.title('Logistic Regression Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig(f"{results_dir}/logistic_regression_confusion_matrix.png")
plt.close()

# ROC Curve
print("Creating ROC curve...")
lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_y_pred_prob)
lr_roc_auc = auc(lr_fpr, lr_tpr)

plt.figure(figsize=(8, 6))
plt.plot(lr_fpr, lr_tpr, color='darkorange', lw=2, label=f'ROC curve (area = {lr_roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Logistic Regression ROC Curve')
plt.legend(loc="lower right")
plt.savefig(f"{results_dir}/logistic_regression_roc_curve.png")
plt.close()

# Feature importance (coefficients)
print("Plotting feature importance...")
lr_feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': np.abs(lr_model.coef_[0])  # Take absolute value of coefficients
})
lr_feature_importance = lr_feature_importance.sort_values('Importance', ascending=False)

plt.figure(figsize=(10, 8))
sns.barplot(x='Importance', y='Feature', data=lr_feature_importance.head(10), palette='viridis')
plt.title('Feature Importance (Logistic Regression Coefficients)')
plt.xlabel('Absolute Coefficient Value')
plt.tight_layout()
plt.savefig(f"{results_dir}/logistic_regression_feature_importance.png")
plt.close()

# Store LR performance
model_performance['Logistic Regression'] = {
    'Accuracy': lr_accuracy,
    'ROC AUC': lr_roc_auc
}

#################################
# RANDOM FOREST MODEL
#################################

print("\n" + "="*50)
print("RANDOM FOREST MODEL")
print("="*50)

# Train the Random Forest model
print("\nTraining Random Forest model...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)  # Note: Random Forest doesn't require scaling

# Make predictions
print("\nMaking predictions...")
rf_y_pred = rf_model.predict(X_test)
rf_y_pred_prob = rf_model.predict_proba(X_test)[:, 1]  # Probabilities for positive class

# Evaluate the model
print("\nEvaluating model performance...")
rf_accuracy = accuracy_score(y_test, rf_y_pred)
print(f"Accuracy: {rf_accuracy:.4f}")

# Classification report
print("\nClassification Report:")
rf_report = classification_report(y_test, rf_y_pred)
print(rf_report)

# Confusion Matrix
print("\nCreating confusion matrix...")
plt.figure(figsize=(8, 6))
rf_cm = confusion_matrix(y_test, rf_y_pred)
sns.heatmap(rf_cm, annot=True, fmt='d', cmap='Greens')
plt.title('Random Forest Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig(f"{results_dir}/random_forest_confusion_matrix.png")
plt.close()

# ROC Curve
print("Creating ROC curve...")
rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_y_pred_prob)
rf_roc_auc = auc(rf_fpr, rf_tpr)

plt.figure(figsize=(8, 6))
plt.plot(rf_fpr, rf_tpr, color='forestgreen', lw=2, label=f'ROC curve (area = {rf_roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Random Forest ROC Curve')
plt.legend(loc="lower right")
plt.savefig(f"{results_dir}/random_forest_roc_curve.png")
plt.close()

# Feature importance
print("Plotting feature importance...")
rf_feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
})
rf_feature_importance = rf_feature_importance.sort_values('Importance', ascending=False)

plt.figure(figsize=(10, 8))
sns.barplot(x='Importance', y='Feature', data=rf_feature_importance.head(10), palette='viridis')
plt.title('Feature Importance (Random Forest)')
plt.xlabel('Feature Importance')
plt.tight_layout()
plt.savefig(f"{results_dir}/random_forest_feature_importance.png")
plt.close()

# Store RF performance
model_performance['Random Forest'] = {
    'Accuracy': rf_accuracy,
    'ROC AUC': rf_roc_auc
}

#################################
# DECISION TREE MODEL
#################################

print("\n" + "="*50)
print("DECISION TREE MODEL")
print("="*50)

# Train the Decision Tree model
print("\nTraining Decision Tree model...")
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)

# Make predictions
print("\nMaking predictions...")
dt_y_pred = dt_model.predict(X_test)
dt_y_pred_prob = dt_model.predict_proba(X_test)[:, 1]  # Probabilities for positive class

# Evaluate the model
print("\nEvaluating model performance...")
dt_accuracy = accuracy_score(y_test, dt_y_pred)
print(f"Accuracy: {dt_accuracy:.4f}")

# Classification report
print("\nClassification Report:")
dt_report = classification_report(y_test, dt_y_pred)
print(dt_report)

# Confusion Matrix
print("\nCreating confusion matrix...")
plt.figure(figsize=(8, 6))
dt_cm = confusion_matrix(y_test, dt_y_pred)
sns.heatmap(dt_cm, annot=True, fmt='d', cmap='Oranges')
plt.title('Decision Tree Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig(f"{results_dir}/decision_tree_confusion_matrix.png")
plt.close()

# ROC Curve
print("Creating ROC curve...")
dt_fpr, dt_tpr, _ = roc_curve(y_test, dt_y_pred_prob)
dt_roc_auc = auc(dt_fpr, dt_tpr)

plt.figure(figsize=(8, 6))
plt.plot(dt_fpr, dt_tpr, color='darkorange', lw=2, label=f'ROC curve (area = {dt_roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Decision Tree ROC Curve')
plt.legend(loc="lower right")
plt.savefig(f"{results_dir}/decision_tree_roc_curve.png")
plt.close()

# Feature importance
print("Plotting feature importance...")
dt_feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': dt_model.feature_importances_
})
dt_feature_importance = dt_feature_importance.sort_values('Importance', ascending=False)

plt.figure(figsize=(10, 8))
sns.barplot(x='Importance', y='Feature', data=dt_feature_importance.head(10), palette='viridis')
plt.title('Feature Importance (Decision Tree)')
plt.xlabel('Feature Importance')
plt.tight_layout()
plt.savefig(f"{results_dir}/decision_tree_feature_importance.png")
plt.close()

# Store DT performance
model_performance['Decision Tree'] = {
    'Accuracy': dt_accuracy,
    'ROC AUC': dt_roc_auc
}

#################################
# XGBOOST MODEL
#################################

print("\n" + "="*50)
print("XGBOOST MODEL")
print("="*50)

# Train the XGBoost model
print("\nTraining XGBoost model...")
# Create DMatrix for XGBoost
dtrain = xgb.DMatrix(X_train, label=y_train)
dtest = xgb.DMatrix(X_test, label=y_test)

# Set parameters for XGBoost
xgb_params = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'eta': 0.1,
    'max_depth': 5,
    'min_child_weight': 1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'seed': 42
}

# Train model
xgb_model = xgb.train(xgb_params, dtrain, num_boost_round=100)

# Make predictions
print("\nMaking predictions...")
xgb_y_pred_prob = xgb_model.predict(dtest)
xgb_y_pred = (xgb_y_pred_prob > 0.5).astype(int)

# Evaluate the model
print("\nEvaluating model performance...")
xgb_accuracy = accuracy_score(y_test, xgb_y_pred)
print(f"Accuracy: {xgb_accuracy:.4f}")

# Classification report
print("\nClassification Report:")
xgb_report = classification_report(y_test, xgb_y_pred)
print(xgb_report)

# Confusion Matrix
print("\nCreating confusion matrix...")
plt.figure(figsize=(8, 6))
xgb_cm = confusion_matrix(y_test, xgb_y_pred)
sns.heatmap(xgb_cm, annot=True, fmt='d', cmap='PuRd')
plt.title('XGBoost Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig(f"{results_dir}/xgboost_confusion_matrix.png")
plt.close()

# ROC Curve
print("Creating ROC curve...")
xgb_fpr, xgb_tpr, _ = roc_curve(y_test, xgb_y_pred_prob)
xgb_roc_auc = auc(xgb_fpr, xgb_tpr)

plt.figure(figsize=(8, 6))
plt.plot(xgb_fpr, xgb_tpr, color='purple', lw=2, label=f'ROC curve (area = {xgb_roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('XGBoost ROC Curve')
plt.legend(loc="lower right")
plt.savefig(f"{results_dir}/xgboost_roc_curve.png")
plt.close()

# Feature importance
print("Plotting feature importance...")
# Get feature importance from the model
xgb_feature_importance = xgb_model.get_score(importance_type='weight')
# Convert to DataFrame
xgb_importance_df = pd.DataFrame({
    'Feature': list(xgb_feature_importance.keys()),
    'Importance': list(xgb_feature_importance.values())
})
xgb_importance_df = xgb_importance_df.sort_values('Importance', ascending=False)

plt.figure(figsize=(10, 8))
sns.barplot(x='Importance', y='Feature', data=xgb_importance_df.head(10), palette='viridis')
plt.title('Feature Importance (XGBoost)')
plt.xlabel('Feature Importance (Weight)')
plt.tight_layout()
plt.savefig(f"{results_dir}/xgboost_feature_importance.png")
plt.close()

# Store XGB performance
model_performance['XGBoost'] = {
    'Accuracy': xgb_accuracy,
    'ROC AUC': xgb_roc_auc
}

#################################
# MODEL COMPARISON
#################################

# Compare ROC curves
plt.figure(figsize=(10, 8))
plt.plot(lr_fpr, lr_tpr, color='darkorange', lw=2, label=f'Logistic Regression (AUC = {lr_roc_auc:.2f})')
plt.plot(rf_fpr, rf_tpr, color='forestgreen', lw=2, label=f'Random Forest (AUC = {rf_roc_auc:.2f})')
plt.plot(dt_fpr, dt_tpr, color='blue', lw=2, label=f'Decision Tree (AUC = {dt_roc_auc:.2f})')
plt.plot(xgb_fpr, xgb_tpr, color='purple', lw=2, label=f'XGBoost (AUC = {xgb_roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve Comparison')
plt.legend(loc="lower right")
plt.savefig(f"{results_dir}/model_comparison_roc.png")
plt.close()

# Compare feature importance
# Create a unified feature importance DataFrame
# Need to handle XGBoost feature names which might be different format
# Map XGBoost feature names back to original feature names if needed
feature_name_map = {f'f{i}': name for i, name in enumerate(X.columns)}

# Get all important features from all models
top_features = set(lr_feature_importance['Feature'].head(10).tolist() + 
                  rf_feature_importance['Feature'].head(10).tolist() +
                  dt_feature_importance['Feature'].head(10).tolist())

# Add XGBoost features if they exist
if not xgb_importance_df.empty:
    # Map feature names if needed
    if 'f0' in xgb_importance_df['Feature'].values[0]:
        xgb_importance_df['Feature'] = xgb_importance_df['Feature'].map(feature_name_map)
    top_features.update(xgb_importance_df['Feature'].head(10).tolist())

comparison_df = pd.DataFrame({'Feature': list(top_features)})
comparison_df = comparison_df.merge(
    lr_feature_importance[['Feature', 'Importance']].rename(columns={'Importance': 'LR_Importance'}),
    on='Feature', how='left'
)
comparison_df = comparison_df.merge(
    rf_feature_importance[['Feature', 'Importance']].rename(columns={'Importance': 'RF_Importance'}),
    on='Feature', how='left'
)
comparison_df = comparison_df.merge(
    dt_feature_importance[['Feature', 'Importance']].rename(columns={'Importance': 'DT_Importance'}),
    on='Feature', how='left'
)

# Add XGBoost features if available
if not xgb_importance_df.empty:
    comparison_df = comparison_df.merge(
        xgb_importance_df[['Feature', 'Importance']].rename(columns={'Importance': 'XGB_Importance'}),
        on='Feature', how='left'
    )

comparison_df = comparison_df.fillna(0)
comparison_df = comparison_df.sort_values('LR_Importance', ascending=False)

# Normalize importance values to make them comparable
comparison_df['LR_Importance'] = comparison_df['LR_Importance'] / comparison_df['LR_Importance'].max()
comparison_df['RF_Importance'] = comparison_df['RF_Importance'] / comparison_df['RF_Importance'].max()
comparison_df['DT_Importance'] = comparison_df['DT_Importance'] / comparison_df['DT_Importance'].max()
if 'XGB_Importance' in comparison_df.columns:
    comparison_df['XGB_Importance'] = comparison_df['XGB_Importance'] / comparison_df['XGB_Importance'].max()

# Plot comparison
plt.figure(figsize=(12, 10))
value_vars = ['LR_Importance', 'RF_Importance', 'DT_Importance']
if 'XGB_Importance' in comparison_df.columns:
    value_vars.append('XGB_Importance')
    
comparison_df_melted = pd.melt(comparison_df, 
                              id_vars=['Feature'], 
                              value_vars=value_vars,
                              var_name='Model', value_name='Normalized Importance')

sns.barplot(x='Normalized Importance', y='Feature', hue='Model', data=comparison_df_melted)
plt.title('Feature Importance Comparison (Normalized)')
plt.xlabel('Normalized Importance')
plt.tight_layout()
plt.savefig(f"{results_dir}/feature_importance_comparison.png")
plt.close()

# Calculate and save model comparison metrics
print("\nSaving model comparison metrics...")
performance_list = [
    {'Model': 'Logistic Regression', 'Accuracy': lr_accuracy, 'ROC_AUC': lr_roc_auc},
    {'Model': 'Random Forest', 'Accuracy': rf_accuracy, 'ROC_AUC': rf_roc_auc},
    {'Model': 'Decision Tree', 'Accuracy': dt_accuracy, 'ROC_AUC': dt_roc_auc},
    {'Model': 'XGBoost', 'Accuracy': xgb_accuracy, 'ROC_AUC': xgb_roc_auc}
]
performance_df = pd.DataFrame(performance_list)
performance_df.to_csv(f"{results_dir}/model_comparison.csv", index=False)

print("\nModel training and evaluation complete!")
print(f"Results saved to {results_dir}/ directory")

# Print a comparison summary
print("\n" + "="*50)
print("MODEL COMPARISON SUMMARY:")
print("="*50)
print(f"Dataset: {'Selected features' if feature_selection else 'Full preprocessed dataset'}")
print(f"Number of features: {X.shape[1]}")
print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")
print("="*50)
print("Logistic Regression:")
print(f"  Accuracy: {lr_accuracy:.4f}")
print(f"  ROC AUC:  {lr_roc_auc:.4f}")
print("Random Forest:")
print(f"  Accuracy: {rf_accuracy:.4f}")
print(f"  ROC AUC:  {rf_roc_auc:.4f}")
print("Decision Tree:")
print(f"  Accuracy: {dt_accuracy:.4f}")
print(f"  ROC AUC:  {dt_roc_auc:.4f}")
print("XGBoost:")
print(f"  Accuracy: {xgb_accuracy:.4f}")
print(f"  ROC AUC:  {xgb_roc_auc:.4f}")
print("="*50)
print("Top 5 features (Logistic Regression):")
for i, row in lr_feature_importance.head(5).iterrows():
    print(f"  {row['Feature']}: {row['Importance']:.4f}")
print("Top 5 features (Random Forest):")
for i, row in rf_feature_importance.head(5).iterrows():
    print(f"  {row['Feature']}: {row['Importance']:.4f}")
print("Top 5 features (Decision Tree):")
for i, row in dt_feature_importance.head(5).iterrows():
    print(f"  {row['Feature']}: {row['Importance']:.4f}")
print("Top 5 features (XGBoost):")
for i, row in xgb_importance_df.head(5).iterrows():
    print(f"  {row['Feature']}: {row['Importance']:.4f}")
print("="*50)

# Determine the best model
models = ['Logistic Regression', 'Random Forest', 'Decision Tree', 'XGBoost']
accuracies = [lr_accuracy, rf_accuracy, dt_accuracy, xgb_accuracy]
aucs = [lr_roc_auc, rf_roc_auc, dt_roc_auc, xgb_roc_auc]

best_accuracy_model = models[accuracies.index(max(accuracies))]
best_auc_model = models[aucs.index(max(aucs))]

print(f"Best model by accuracy: {best_accuracy_model} ({max(accuracies):.4f})")
print(f"Best model by ROC AUC: {best_auc_model} ({max(aucs):.4f})")
print("="*50)