import pandas as pd
import numpy as np
from loan_approval_predictor import LoanApprovalPredictor

def get_user_input():
    """Get user input for loan application features"""
    print("\n" + "="*50)
    print("LOAN APPROVAL PREDICTION SYSTEM")
    print("="*50)
    print("Please enter the following information about the loan application:")
    
    features = {}
    
    # Term (in months)
    while True:
        try:
            features['Term'] = float(input("Loan Term (in months, e.g., 60, 84, 120): "))
            if features['Term'] <= 0:
                print("Term must be a positive number. Please try again.")
                continue
            break
        except ValueError:
            print("Please enter a valid number.")
    
    # Same State
    while True:
        same_state = input("Is the bank in the same state as the business? (yes/no): ").lower()
        if same_state in ['yes', 'y']:
            features['SameState'] = 1
            break
        elif same_state in ['no', 'n']:
            features['SameState'] = 0
            break
        else:
            print("Please enter 'yes' or 'no'.")
    
    # SBA Percent
    while True:
        try:
            features['SBA_Percent'] = float(input("SBA Guarantee Percentage (0-100): "))
            if features['SBA_Percent'] < 0 or features['SBA_Percent'] > 100:
                print("Percentage must be between 0 and 100. Please try again.")
                continue
            break
        except ValueError:
            print("Please enter a valid number.")
    
    # Processing Time
    while True:
        try:
            features['ProcessingTime'] = float(input("Processing Time (in days): "))
            if features['ProcessingTime'] < 0:
                print("Processing time cannot be negative. Please try again.")
                continue
            break
        except ValueError:
            print("Please enter a valid number.")
    
    # SBA Approved Amount
    while True:
        try:
            features['SBA_Appv'] = float(input("SBA Approved Amount ($): "))
            if features['SBA_Appv'] < 0:
                print("Amount cannot be negative. Please try again.")
                continue
            break
        except ValueError:
            print("Please enter a valid number.")
    
    # Urban/Rural
    while True:
        urban_rural = input("Is the business in an urban area? (yes/no): ").lower()
        if urban_rural in ['yes', 'y']:
            features['UrbanRural'] = 1
            break
        elif urban_rural in ['no', 'n']:
            features['UrbanRural'] = 0
            break
        else:
            print("Please enter 'yes' or 'no'.")
    
    # Gross Approval
    while True:
        try:
            features['GrAppv'] = float(input("Gross Approved Amount ($): "))
            if features['GrAppv'] < 0:
                print("Amount cannot be negative. Please try again.")
                continue
            break
        except ValueError:
            print("Please enter a valid number.")
    
    # Number of Employees
    while True:
        try:
            features['NoEmp'] = float(input("Number of Employees: "))
            if features['NoEmp'] < 0:
                print("Employee count cannot be negative. Please try again.")
                continue
            break
        except ValueError:
            print("Please enter a valid number.")
    
    # Retained Jobs
    while True:
        try:
            features['RetainedJob'] = float(input("Number of Jobs Retained: "))
            if features['RetainedJob'] < 0:
                print("Job count cannot be negative. Please try again.")
                continue
            break
        except ValueError:
            print("Please enter a valid number.")
    
    # Calculate Loan Per Employee
    if features['NoEmp'] > 0:
        features['LoanPerEmployee'] = features['GrAppv'] / features['NoEmp']
    else:
        features['LoanPerEmployee'] = features['GrAppv']  # Handle division by zero
    
    return features

def main():
    """Main function to load model and make predictions"""
    try:
        # Load the pre-trained model
        predictor = LoanApprovalPredictor().load_model()
        
        # Get user input
        application_data = get_user_input()
        
        # Show a summary of the application
        print("\n" + "="*50)
        print("APPLICATION SUMMARY")
        print("="*50)
        for key, value in application_data.items():
            if key == 'SameState':
                print(f"{key}: {'Yes' if value == 1 else 'No'}")
            elif key == 'UrbanRural':
                print(f"Urban Area: {'Yes' if value == 1 else 'No'}")
            elif key in ['SBA_Appv', 'GrAppv', 'LoanPerEmployee']:
                print(f"{key}: ${value:,.2f}")
            else:
                print(f"{key}: {value}")
        
        # Make prediction
        prediction, probability = predictor.predict_single_application(application_data)
        
        # Display result
        print("\n" + "="*50)
        print("PREDICTION RESULT")
        print("="*50)
        
        if prediction == 0:
            risk_level = "LOW RISK"
            emoji = "✅"
            message = "The loan is likely to be repaid."
        else:
            risk_level = "HIGH RISK"
            emoji = "⚠️"
            message = "The loan has a high risk of default."
        
        print(f"Risk Assessment: {emoji} {risk_level}")
        print(f"Probability of Default: {probability:.2%}")
        print(f"Probability of Repayment: {1-probability:.2%}")
        print(f"\nSuggested Action: {message}")
        
        # If high risk, suggest what could improve the application
        if prediction == 1:
            print("\nPotential factors increasing risk:")
            
            if application_data['Term'] > 120:
                print("- Long loan term (over 10 years)")
            
            if application_data['SBA_Percent'] < 50:
                print("- Low SBA guarantee percentage")
            
            if application_data['NoEmp'] < 3:
                print("- Small number of employees")
            
            if application_data['LoanPerEmployee'] > 100000:
                print("- High loan amount per employee")
        
        print("="*50)
    
    except Exception as e:
        print(f"Error: {e}")
        print("Please make sure the model has been trained correctly.")

if __name__ == "__main__":
    main() 