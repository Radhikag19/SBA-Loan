import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.svm import SVC
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import os
import time
import joblib
import warnings
warnings.filterwarnings('ignore')

def run_svm_model(data_path="sba_loans_preprocessed.csv", results_dir='model_results/svm', use_linear_kernel=True):
    """
    Train and evaluate a Support Vector Machine model for loan default prediction.
    
    Parameters:
        data_path (str): Path to the preprocessed data CSV file
        results_dir (str): Directory to save results
        use_linear_kernel (bool): If True, uses linear kernel which is faster but may be less accurate
                                 If False, uses RBF kernel which is more powerful but slower
    """
    print("\n" + "="*50)
    print("SUPPORT VECTOR MACHINE MODEL")
    print("="*50)
    
    # Create results directory if it doesn't exist
    os.makedirs(results_dir, exist_ok=True)
    
    # Load data
    print("\nLoading data...")
    data = pd.read_csv(data_path)
    
    # Extract features and target
    X = data.drop('Default', axis=1)
    y = data['Default']
    
    # Identify numeric and categorical columns
    numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
    
    print(f"\nNumeric columns: {len(numeric_cols)}")
    print(f"Categorical columns: {len(categorical_cols)}")
    
    # Split data into training and testing sets
    print("\nSplitting data into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Create preprocessing pipeline for both numeric and categorical features
    if categorical_cols:
        # If we have categorical columns, create a column transformer
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numeric_cols),
                ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_cols)
            ],
            remainder='passthrough'
        )
    else:
        # If we only have numeric columns, just use the scaler
        preprocessor = StandardScaler()
    
    # Select the appropriate kernel based on parameter
    kernel = 'linear' if use_linear_kernel else 'rbf'
    print(f"\nUsing SVM with {kernel} kernel...")
    
    # Create pipeline
    svm_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', SVC(kernel=kernel, probability=True, random_state=42))
    ])
    
    # Record start time
    start_time = time.time()
    
    # Train the SVM model
    print("\nTraining SVM model...")
    print("This may take a while...")
    svm_pipeline.fit(X_train, y_train)
    
    # Record training time
    training_time = time.time() - start_time
    print(f"SVM training completed in {training_time:.2f} seconds")
    
    # Save the model
    print("\nSaving model...")
    joblib.dump(svm_pipeline, f"{results_dir}/svm_model.pkl")
    
    # Make predictions
    print("\nMaking predictions...")
    svm_y_pred = svm_pipeline.predict(X_test)
    svm_y_pred_prob = svm_pipeline.predict_proba(X_test)[:, 1]  # Probabilities for positive class
    
    # Evaluate the model
    print("\nEvaluating model performance...")
    svm_accuracy = accuracy_score(y_test, svm_y_pred)
    print(f"Accuracy: {svm_accuracy:.4f}")
    
    # Classification report
    print("\nClassification Report:")
    svm_report = classification_report(y_test, svm_y_pred)
    print(svm_report)
    
    # Save classification report to file
    with open(f"{results_dir}/svm_classification_report.txt", 'w') as f:
        f.write(f"Accuracy: {svm_accuracy:.4f}\n\n")
        f.write(svm_report)
    
    # Confusion Matrix
    print("\nCreating confusion matrix...")
    plt.figure(figsize=(8, 6))
    svm_cm = confusion_matrix(y_test, svm_y_pred)
    sns.heatmap(svm_cm, annot=True, fmt='d', cmap='Blues')
    plt.title('SVM Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(f"{results_dir}/svm_confusion_matrix.png")
    plt.close()
    
    # ROC Curve
    print("Creating ROC curve...")
    svm_fpr, svm_tpr, _ = roc_curve(y_test, svm_y_pred_prob)
    svm_roc_auc = auc(svm_fpr, svm_tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(svm_fpr, svm_tpr, color='teal', lw=2, label=f'ROC curve (area = {svm_roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('SVM ROC Curve')
    plt.legend(loc="lower right")
    plt.savefig(f"{results_dir}/svm_roc_curve.png")
    plt.close()
    
    # Save model performance metrics
    performance = {
        'Accuracy': svm_accuracy,
        'ROC_AUC': svm_roc_auc,
        'Training_Time': training_time,
        'Kernel': kernel
    }
    pd.DataFrame([performance]).to_csv(f"{results_dir}/svm_performance.csv", index=False)
    
    # Return performance metrics for potential comparison
    return svm_accuracy, svm_roc_auc, svm_fpr, svm_tpr

if __name__ == "__main__":
    # Use the file that exists in the root directory
    data_path = "sba_loans_preprocessed.csv"
    
    # Use linear kernel for faster training (set to False for potentially better but slower results)
    use_linear_kernel = True
    
    # Run SVM model
    svm_accuracy, svm_roc_auc, svm_fpr, svm_tpr = run_svm_model(
        data_path, 
        use_linear_kernel=use_linear_kernel
    )
    
    print("\n" + "="*50)
    print(f"SVM MODEL RESULTS:")
    print(f"Accuracy: {svm_accuracy:.4f}")
    print(f"ROC AUC:  {svm_roc_auc:.4f}")
    print("="*50) 