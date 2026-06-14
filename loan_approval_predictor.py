import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

class LoanApprovalPredictor:
    """
    A class to train, evaluate and deploy a loan approval prediction model
    using the best features and XGBoost algorithm
    """
    
    def __init__(self, model_dir='loan_predictor_model'):
        """
        Initialize the predictor
        
        Parameters:
            model_dir (str): Directory to save/load the model
        """
        self.model_dir = model_dir
        self.model = None
        self.preprocessing_pipeline = None
        self.feature_names = None
        
        # Create model directory if it doesn't exist
        if not os.path.exists(model_dir):
            os.makedirs(model_dir)
    
    def train(self, data_path, test_size=0.2, random_state=42):
        """
        Train the XGBoost model on selected features
        
        Parameters:
            data_path (str): Path to the dataset with selected features
            test_size (float): Size of test set (0-1)
            random_state (int): Random seed for reproducibility
        
        Returns:
            dict: Dictionary with model performance metrics
        """
        print(f"Loading data from {data_path}...")
        df = pd.read_csv(data_path)
        
        # Check if Default column exists
        if 'Default' not in df.columns:
            raise ValueError("Dataset must contain a 'Default' column as the target variable")
        
        # Store the feature names for later use
        self.feature_names = [col for col in df.columns if col != 'Default']
        print(f"Selected features: {', '.join(self.feature_names)}")
        
        # Split features and target
        X = df.drop('Default', axis=1)
        y = df['Default']
        
        # Split into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Testing set: {X_test.shape[0]} samples")
        
        # Identify numeric and categorical features
        numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_features = X.select_dtypes(include=['object', 'bool', 'category']).columns.tolist()
        
        print(f"Numeric features: {len(numeric_features)}")
        print(f"Categorical features: {len(categorical_features)}")
        
        # Create preprocessing pipeline
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numeric_features),
                ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features)
            ] if categorical_features else [
                ('num', StandardScaler(), numeric_features)
            ],
            remainder='passthrough'
        )
        
        # XGBoost parameters
        xgb_params = {
            'n_estimators': 100,
            'max_depth': 5,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'objective': 'binary:logistic',
            'random_state': random_state
        }
        
        # Create a full pipeline including preprocessing and model
        self.model = Pipeline([
            ('preprocessor', preprocessor),
            ('classifier', xgb.XGBClassifier(**xgb_params))
        ])
        
        # Train the model
        print("Training XGBoost model...")
        self.model.fit(X_train, y_train)
        
        # Save the model
        self.save_model()
        
        # Evaluate the model
        results = self.evaluate(X_test, y_test)
        
        return results
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate the model on test data
        
        Parameters:
            X_test (DataFrame): Feature test data
            y_test (Series): Target test data
        
        Returns:
            dict: Model performance metrics
        """
        if self.model is None:
            raise ValueError("Model hasn't been trained yet. Call train() first.")
        
        # Make predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        
        # Create confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        # Calculate ROC curve and AUC
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        # Print results
        print(f"Accuracy: {accuracy:.4f}")
        print(f"ROC AUC: {roc_auc:.4f}")
        
        # Debug: Print all available keys in the report
        print("Available keys in classification report:", list(report.keys()))
        
        # Try to find positive class (1.0 or 1 or '1')
        pos_label = None
        for key in report.keys():
            if isinstance(key, (int, float, str)) and str(key) in ['1', '1.0']:
                pos_label = key
                break
        
        # If that didn't work, just take the second class (assuming binary classification)
        if pos_label is None and len(report.keys()) >= 3:  # At least 2 classes plus metadata
            class_keys = [k for k in report.keys() if k not in ['accuracy', 'macro avg', 'weighted avg']]
            if len(class_keys) >= 2:
                pos_label = class_keys[1]  # Assuming second class is positive
        
        if pos_label is not None:
            print(f"Using class '{pos_label}' as positive class")
            print(f"Precision (Default=1): {report[pos_label]['precision']:.4f}")
            print(f"Recall (Default=1): {report[pos_label]['recall']:.4f}")
            print(f"F1 Score (Default=1): {report[pos_label]['f1-score']:.4f}")
        else:
            print("Warning: Could not identify positive class in results")
            print("Will use 'macro avg' instead")
            print(f"Precision (macro avg): {report['macro avg']['precision']:.4f}")
            print(f"Recall (macro avg): {report['macro avg']['recall']:.4f}")
            print(f"F1 Score (macro avg): {report['macro avg']['f1-score']:.4f}")
        
        # Plot confusion matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig(f"{self.model_dir}/confusion_matrix.png")
        plt.close()
        
        # Plot ROC curve
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.savefig(f"{self.model_dir}/roc_curve.png")
        plt.close()
        
        # Return metrics as a dictionary
        results = {
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'confusion_matrix': cm,
            'fpr': fpr,
            'tpr': tpr
        }
        
        # Add metrics for positive class if available
        if pos_label is not None:
            results.update({
                'precision': report[pos_label]['precision'],
                'recall': report[pos_label]['recall'],
                'f1_score': report[pos_label]['f1-score']
            })
        else:
            results.update({
                'precision': report['macro avg']['precision'],
                'recall': report['macro avg']['recall'],
                'f1_score': report['macro avg']['f1-score']
            })
        
        # Save results to CSV
        metrics = ['Accuracy', 'ROC AUC', 'Precision', 'Recall', 'F1 Score']
        values = [
            accuracy, 
            roc_auc,
            results['precision'],
            results['recall'],
            results['f1_score']
        ]
        
        results_df = pd.DataFrame({
            'Metric': metrics,
            'Value': values
        })
        results_df.to_csv(f"{self.model_dir}/model_performance.csv", index=False)
        
        return results
    
    def save_model(self):
        """Save the trained model to disk"""
        if self.model is None:
            raise ValueError("No model to save. Train a model first.")
        
        joblib.dump(self.model, f"{self.model_dir}/loan_approval_model.pkl")
        
        # Save feature names
        with open(f"{self.model_dir}/feature_names.txt", 'w') as f:
            f.write('\n'.join(self.feature_names))
        
        print(f"Model saved to {self.model_dir}/loan_approval_model.pkl")
    
    def load_model(self):
        """Load a saved model from disk"""
        model_path = f"{self.model_dir}/loan_approval_model.pkl"
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"No model found at {model_path}")
        
        self.model = joblib.load(model_path)
        
        # Load feature names
        with open(f"{self.model_dir}/feature_names.txt", 'r') as f:
            self.feature_names = f.read().splitlines()
        
        print(f"Model loaded from {model_path}")
        print(f"Model expects these features: {', '.join(self.feature_names)}")
        
        return self
    
    def predict(self, data):
        """
        Predict loan approval for new data
        
        Parameters:
            data (DataFrame): Data with the same features used during training
        
        Returns:
            array: Predicted loan approval (0=approved, 1=defaulted)
            array: Probability of default
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() or train() first.")
        
        # Check if data has the right features
        missing_features = set(self.feature_names) - set(data.columns)
        if missing_features:
            raise ValueError(f"Missing features in input data: {', '.join(missing_features)}")
        
        # Make predictions
        predictions = self.model.predict(data)
        probabilities = self.model.predict_proba(data)[:, 1]
        
        return predictions, probabilities
    
    def predict_single_application(self, application_data):
        """
        Predict loan approval for a single application
        
        Parameters:
            application_data (dict): Dictionary with application features
        
        Returns:
            int: Prediction (0=approved, 1=defaulted)
            float: Probability of default
        """
        # Convert dictionary to DataFrame
        df = pd.DataFrame([application_data])
        
        # Check for missing features
        missing_features = set(self.feature_names) - set(df.columns)
        if missing_features:
            raise ValueError(f"Missing features in application: {', '.join(missing_features)}")
        
        # Make prediction
        prediction, probability = self.predict(df)
        
        return prediction[0], probability[0]
    
    def feature_importance(self):
        """
        Get feature importance from the model
        
        Returns:
            DataFrame: Feature importance scores
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() or train() first.")
        
        # Extract the XGBoost model from the pipeline
        xgb_model = self.model.named_steps['classifier']
        
        # Get feature names after preprocessing (harder with OneHotEncoder)
        # For simplicity, we'll use the original feature names, acknowledging this is approximate
        importance = pd.DataFrame({
            'Feature': self.feature_names,
            'Importance': xgb_model.feature_importances_
        })
        
        # Sort by importance
        importance = importance.sort_values('Importance', ascending=False)
        
        # Plot feature importance
        plt.figure(figsize=(10, 8))
        sns.barplot(x='Importance', y='Feature', data=importance)
        plt.title('Feature Importance')
        plt.tight_layout()
        plt.savefig(f"{self.model_dir}/feature_importance.png")
        plt.close()
        
        return importance


def main():
    """Main function to train and evaluate the loan approval prediction model"""
    predictor = LoanApprovalPredictor()
    
    # Train the model
    print("\n" + "="*50)
    print("TRAINING LOAN APPROVAL PREDICTION MODEL")
    print("="*50)
    results = predictor.train("sba_loans_selected_features.csv")
    
    # Print feature importance
    importance = predictor.feature_importance()
    print("\nTop 5 Most Important Features:")
    print(importance.head(5))
    
    # Example of how to make predictions on new applications
    print("\n" + "="*50)
    print("EXAMPLE PREDICTION")
    print("="*50)
    
    # Create a sample application
    # Note: This needs to match the features in your selected features dataset
    sample_application = {
        'Term': 84.0,
        'SameState': 1,
        'SBA_Percent': 75.0,
        'ProcessingTime': 30.0,
        'SBA_Appv': 150000.0,
        'UrbanRural': 1,
        'GrAppv': 200000.0,
        'NoEmp': 10,
        'RetainedJob': 5,
        'LoanPerEmployee': 20000.0
    }
    
    # Make prediction
    prediction, probability = predictor.predict_single_application(sample_application)
    
    # Interpret the result
    status = "Default Risk" if prediction == 1 else "Likely to be Repaid"
    print(f"Sample application prediction: {status}")
    print(f"Probability of default: {probability:.2%}")
    print(f"Probability of repayment: {1-probability:.2%}")
    print("="*50)


if __name__ == "__main__":
    main() 