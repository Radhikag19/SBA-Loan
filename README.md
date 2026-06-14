# SBA Loan Default Prediction System

This project develops machine learning models to predict whether Small Business Administration (SBA) loans will default or be repaid successfully. The system uses historical loan data to train various models and provides an interactive tool for predicting the risk of new loan applications.

## Project Structure

- **models.py**: Contains implementations of multiple machine learning models (Logistic Regression, Random Forest, Decision Tree, XGBoost) for loan default prediction
- **svm_model.py**: Separate implementation of Support Vector Machine model (separated due to longer training time)
- **loan_approval_predictor.py**: Class-based implementation of the best performing model (XGBoost) using selected features
- **predict_loan_approval.py**: Interactive command-line tool for making predictions on new loan applications
- **predict_loans_batch.py**: Batch processing tool for predicting many loan applications at once
- **loan_approval_api.py**: Flask API for making predictions via HTTP requests
- **setup.py**: Helper script to set up dependencies and verify the environment
- **run_api_server.py**: Script to easily run the API server with proper error handling

## Data Preprocessing

The preprocessing pipeline includes:
- Data cleaning and handling missing values
- Feature engineering to create derived metrics
- Feature selection to identify the most important predictors
- Standardization, normalization, and encoding of categorical variables

## Models Evaluated

The following models were trained and evaluated:

| Model | Accuracy | ROC AUC |
|-------|----------|---------|
| Logistic Regression | 0.8479 | 0.8324 |
| Random Forest | 0.9295 | 0.9550 |
| Decision Tree | 0.9057 | 0.8371 |
| XGBoost | 0.9300 | 0.9599 |
| SVM | (Trained separately) | |

XGBoost was selected as the best performing model based on ROC AUC score.

## Selected Features

The most important features for predicting loan default are:
1. Term (loan duration)
2. SameState (whether bank and business are in same state)
3. UrbanRural (urban or rural location)
4. SBA_Appv (SBA approved amount)
5. ProcessingTime (loan processing time)

## How to Use

### Setting Up

Before using the system, run the setup script to check and install dependencies:

```
python setup.py
```

This will:
- Check for required packages and install missing ones
- Verify that all required scripts are present
- Check if the model is trained and ready

### Training the Models

To train all models (except SVM):
```
python models.py
```

To train SVM separately (takes longer):
```
python svm_model.py
```

### Training the XGBoost Model on Selected Features

```
python loan_approval_predictor.py
```

This will:
- Train the XGBoost model on selected features
- Evaluate model performance
- Save the model to the `loan_predictor_model` directory
- Show example prediction

### Making Predictions on New Applications

#### Interactive Predictions (Command Line)

```
python predict_loan_approval.py
```

This interactive tool will:
- Load the pre-trained model
- Prompt you for information about a loan application
- Provide a risk assessment based on the model's prediction
- Suggest potential factors that may be increasing risk

#### Batch Predictions

For processing many loan applications at once:

```
python predict_loans_batch.py --input applications.csv --output results.csv
```

Options:
- `--input`: Path to CSV file with applications to process
- `--output`: Path to save results (default: input_file_predictions.csv)
- `--threshold`: Probability threshold for approval (default: 0.5)
- `--generate`: Generate sample applications (e.g., `--generate 100`)

The batch tool can also generate sample applications for testing:

```
python predict_loans_batch.py --generate 100 --output sample_applications.csv
```

#### API Server

For integrating with other systems, a REST API is available:

```
python run_api_server.py
```

This script will:
- Check if Flask is installed (install if missing)
- Verify the model exists (offer to train if missing)
- Start the API server
- Open your browser to the API documentation page

Alternatively, you can run the API server directly:

```
python loan_approval_api.py
```

API Endpoints:
- `GET /`: API documentation and usage instructions
- `GET /health`: Health check endpoint
- `GET /required_fields`: Get information about required fields
- `POST /predict`: Predict approval for a single loan application
- `POST /predict_batch`: Process multiple loan applications

Example API request (using curl):
```
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Term": 84.0,
    "SameState": 1,
    "SBA_Percent": 75.0,
    "ProcessingTime": 30.0,
    "SBA_Appv": 150000.0,
    "UrbanRural": 1,
    "GrAppv": 200000.0,
    "NoEmp": 10,
    "RetainedJob": 5,
    "LoanPerEmployee": 20000.0
  }'
```

## Requirements

- Python 3.9+
- numpy
- pandas
- scikit-learn
- matplotlib
- seaborn
- xgboost
- joblib
- flask (for API server)

## Future Improvements

- Hyperparameter tuning to further improve model performance
- API development for integration with existing banking systems
- Advanced feature engineering to capture more complex relationships
- Model explainability features to understand prediction drivers 