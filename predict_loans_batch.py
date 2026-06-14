import pandas as pd
import numpy as np
import os
import joblib
from loan_approval_predictor import LoanApprovalPredictor
import sys
import argparse

def predict_loan_approvals(input_file, output_file=None, threshold=0.5):
    """
    Process a batch of loan applications and predict approval/rejection.
    
    Parameters:
        input_file (str): Path to CSV file containing new loan applications
        output_file (str): Path to save results (default: input_file_predictions.csv)
        threshold (float): Probability threshold for classifying as default (0-1)
    
    Returns:
        DataFrame: The applications with prediction results appended
    """
    print(f"\nLoading application data from {input_file}...")
    
    # Load data
    try:
        applications = pd.read_csv(input_file)
        print(f"Loaded {len(applications)} applications.")
    except Exception as e:
        print(f"Error loading file: {e}")
        sys.exit(1)
    
    # Load the model
    print("\nLoading loan prediction model...")
    try:
        predictor = LoanApprovalPredictor().load_model()
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)
    
    # Check if required features are present
    missing_columns = set(predictor.feature_names) - set(applications.columns)
    if missing_columns:
        print(f"Error: Input file is missing required columns: {', '.join(missing_columns)}")
        print(f"Required columns are: {', '.join(predictor.feature_names)}")
        sys.exit(1)
    
    # Process applications in batches
    print("\nPredicting loan approvals...")
    batch_size = 1000  # Process in batches to avoid memory issues with large files
    
    results = []
    total_batches = (len(applications) + batch_size - 1) // batch_size
    
    for i in range(0, len(applications), batch_size):
        batch = applications.iloc[i:i+batch_size]
        batch_features = batch[predictor.feature_names]
        
        # Make predictions
        batch_predictions, batch_probabilities = predictor.predict(batch_features)
        
        # Create results
        batch_results = batch.copy()
        batch_results['predicted_default'] = batch_predictions
        batch_results['default_probability'] = batch_probabilities
        batch_results['approval_probability'] = 1 - batch_probabilities
        batch_results['recommendation'] = np.where(batch_probabilities <= threshold, 'APPROVE', 'REJECT')
        
        results.append(batch_results)
        
        # Print progress
        current_batch = i // batch_size + 1
        print(f"Processed batch {current_batch}/{total_batches} ({len(batch)} applications)")
    
    # Combine all batches
    results_df = pd.concat(results, ignore_index=True)
    
    # Determine default output filename if not provided
    if output_file is None:
        base_name = os.path.splitext(input_file)[0]
        output_file = f"{base_name}_predictions.csv"
    
    # Save results
    results_df.to_csv(output_file, index=False)
    print(f"\nPredictions complete. Results saved to {output_file}")
    
    # Print summary
    approved = sum(results_df['recommendation'] == 'APPROVE')
    rejected = sum(results_df['recommendation'] == 'REJECT')
    approval_rate = approved / len(results_df) * 100
    
    print("\nSUMMARY:")
    print(f"Total applications processed: {len(results_df)}")
    print(f"Recommended approvals: {approved} ({approval_rate:.1f}%)")
    print(f"Recommended rejections: {rejected} ({100-approval_rate:.1f}%)")
    
    return results_df

def generate_sample_applications(num_samples=10, output_file=None):
    """
    Generate a sample set of loan applications for testing.
    
    Parameters:
        num_samples (int): Number of sample applications to generate
        output_file (str): Path to save the sample applications
    
    Returns:
        DataFrame: The generated sample applications
    """
    np.random.seed(42)  # For reproducibility
    
    # Load the model to get required features
    try:
        predictor = LoanApprovalPredictor().load_model()
        feature_names = predictor.feature_names
    except Exception as e:
        print(f"Error loading model: {e}")
        # Fallback to known feature names if model can't be loaded
        feature_names = [
            'Term', 'SameState', 'SBA_Percent', 'ProcessingTime', 
            'SBA_Appv', 'UrbanRural', 'GrAppv', 'NoEmp', 
            'RetainedJob', 'LoanPerEmployee'
        ]
    
    # Create random but realistic values for each feature
    data = {
        'Term': np.random.choice([12, 24, 36, 60, 84, 120, 180, 240, 360], num_samples),
        'SameState': np.random.choice([0, 1], num_samples),
        'SBA_Percent': np.random.uniform(50, 90, num_samples),
        'ProcessingTime': np.random.uniform(10, 100, num_samples),
        'SBA_Appv': np.random.uniform(50000, 500000, num_samples),
        'UrbanRural': np.random.choice([0, 1], num_samples),
        'GrAppv': np.random.uniform(100000, 1000000, num_samples),
        'NoEmp': np.random.randint(1, 50, num_samples),
        'RetainedJob': np.random.randint(0, 30, num_samples)
    }
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Calculate derived features
    df['LoanPerEmployee'] = df['GrAppv'] / df['NoEmp'].replace(0, 1)  # Avoid division by zero
    
    # Keep only the required features
    df = df[feature_names]
    
    # Save to CSV if output file specified
    if output_file:
        df.to_csv(output_file, index=False)
        print(f"Generated {num_samples} sample applications and saved to {output_file}")
    
    return df

def main():
    """Main function to handle command line arguments and run the prediction"""
    parser = argparse.ArgumentParser(description='Predict loan approvals for new applications')
    parser.add_argument('--input', type=str, help='Path to CSV file with applications to process')
    parser.add_argument('--output', type=str, help='Path to save results (default: input_file_predictions.csv)')
    parser.add_argument('--threshold', type=float, default=0.5, help='Probability threshold for approval (default: 0.5)')
    parser.add_argument('--generate', type=int, help='Generate N sample applications instead of using an input file')
    
    args = parser.parse_args()
    
    # Generate sample data if requested
    if args.generate:
        print(f"Generating {args.generate} sample applications...")
        sample_file = args.output if args.output else 'sample_applications.csv'
        applications = generate_sample_applications(args.generate, sample_file)
        
        # Predict on generated data if requested
        if args.input is None:
            predict_loan_approvals(sample_file, args.output, args.threshold)
    
    # Process the input file
    elif args.input:
        predict_loan_approvals(args.input, args.output, args.threshold)
    
    # No arguments provided - run with default settings instead of showing error
    else:
        print("No arguments provided. Running with default settings...")
        print("Generating 20 sample applications and predicting loan approvals...")
        
        # Generate default sample data
        default_sample_file = 'sample_applications.csv'
        generate_sample_applications(20, default_sample_file)
        
        # Process the generated sample data
        predict_loan_approvals(default_sample_file, None, args.threshold)
        
        print("\nTip: For more options, run this script with --help")
        print("Examples:")
        print("  python predict_loans_batch.py --input new_applications.csv")
        print("  python predict_loans_batch.py --generate 100 --output my_samples.csv")
        print("  python predict_loans_batch.py --generate 100 --threshold 0.3")

if __name__ == "__main__":
    main() 