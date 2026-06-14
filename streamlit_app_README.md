# Business Loan Approval Predictor - Streamlit App

This is a Streamlit application for predicting business loan approvals based on various factors. The app provides a beautiful and interactive user interface to help lenders make data-driven decisions.

## Features

- **Individual Loan Assessment**: Analyze single loan applications with detailed risk assessment
- **Batch Processing**: Process multiple applications at once using CSV upload
- **Risk Factor Analysis**: Identify specific factors contributing to higher risk
- **Visualization**: Interactive charts to visualize application metrics
- **Recommendations**: Get suggestions for improving loan approval chances

## Setup and Installation

1. Ensure you have Python 3.8+ installed
2. Clone this repository
3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Run the Streamlit app with the following command:

```bash
streamlit run loan_prediction_app.py
```

The application will start and open in your default web browser at `http://localhost:8501`.

## Using the Application

### Individual Loan Analysis

1. Navigate to the "Loan Application" page
2. Fill in the loan and business details in the form
3. Click the "Predict Loan Approval" button
4. View the prediction result, risk factors, and recommendations

### Batch Processing

1. Navigate to the "Batch Processing" page
2. Prepare a CSV file with multiple loan applications (must include all required fields)
3. Upload the CSV file
4. Click the "Process Batch" button
5. View and download the results

## Required Data Fields

For both individual predictions and batch processing, the following fields are required:

- `Term`: Loan term in months
- `SameState`: Whether the bank is in the same state as the business (1 for Yes, 0 for No)
- `SBA_Percent`: SBA guarantee percentage (0-100)
- `ProcessingTime`: Processing time in days
- `SBA_Appv`: SBA approved amount in dollars
- `UrbanRural`: Whether the business is in an urban area (1 for Yes, 0 for No)
- `GrAppv`: Gross approved amount in dollars
- `NoEmp`: Number of employees
- `RetainedJob`: Number of jobs retained

The system will calculate `LoanPerEmployee` automatically if not provided.

## Sample CSV Format for Batch Processing

```
Term,SameState,SBA_Percent,ProcessingTime,SBA_Appv,UrbanRural,GrAppv,NoEmp,RetainedJob
60,1,75,30,100000,1,150000,10,5
84,0,50,45,75000,1,100000,5,3
120,1,85,20,200000,0,250000,15,10
```

## Troubleshooting

If you encounter any issues:

1. Ensure all dependencies are installed correctly
2. Check that the trained model files exist in the `loan_predictor_model` directory
3. Verify CSV file format for batch processing
4. For any error messages, check the Streamlit output in the terminal

## License

This project is licensed under the MIT License - see the LICENSE file for details. 