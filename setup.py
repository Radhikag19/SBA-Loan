#!/usr/bin/env python3
"""
Setup script for SBA Loan Prediction System
This script installs all required dependencies and checks if everything is properly set up.
"""

import os
import sys
import subprocess
import pkg_resources

# List of required packages
REQUIRED_PACKAGES = [
    'pandas',
    'numpy',
    'matplotlib',
    'seaborn',
    'scikit-learn',
    'xgboost',
    'joblib',
    'flask'
]

def install_package(package):
    """Install a package using pip"""
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        return True
    except subprocess.CalledProcessError:
        return False

def check_dependencies():
    """Check if all required packages are installed, and install missing ones"""
    print("Checking dependencies...")
    missing_packages = []
    
    # Check for each required package
    for package in REQUIRED_PACKAGES:
        try:
            pkg_resources.get_distribution(package)
            print(f"✓ {package} is installed")
        except pkg_resources.DistributionNotFound:
            print(f"✗ {package} is missing")
            missing_packages.append(package)
    
    # Install missing packages
    if missing_packages:
        print("\nInstalling missing packages...")
        for package in missing_packages:
            print(f"Installing {package}...")
            if install_package(package):
                print(f"✓ Successfully installed {package}")
            else:
                print(f"✗ Failed to install {package}")
                return False
    
    return True

def check_model_files():
    """Check if model files exist"""
    print("\nChecking model files...")
    model_dir = "loan_predictor_model"
    model_file = os.path.join(model_dir, "loan_approval_model.pkl")
    
    if not os.path.exists(model_dir):
        print(f"✗ Model directory '{model_dir}' not found")
        print("You need to train the model first using loan_approval_predictor.py")
        return False
    
    if not os.path.exists(model_file):
        print(f"✗ Model file '{model_file}' not found")
        print("You need to train the model first using loan_approval_predictor.py")
        return False
    
    print(f"✓ Model is present at {model_file}")
    return True

def verify_scripts():
    """Verify that all required scripts exist"""
    print("\nVerifying script files...")
    required_scripts = [
        "models.py",
        "svm_model.py", 
        "loan_approval_predictor.py",
        "predict_loan_approval.py",
        "predict_loans_batch.py",
        "loan_approval_api.py"
    ]
    
    all_present = True
    for script in required_scripts:
        if os.path.exists(script):
            print(f"✓ {script} is present")
        else:
            print(f"✗ {script} is missing")
            all_present = False
    
    return all_present

def main():
    """Main function"""
    print("=" * 60)
    print("SBA LOAN PREDICTION SYSTEM SETUP")
    print("=" * 60)
    
    # Check dependencies
    if not check_dependencies():
        print("\nFailed to install all required dependencies.")
        print("Please install them manually using pip.")
        return 1
    
    # Verify scripts
    if not verify_scripts():
        print("\nSome required script files are missing.")
        print("Please make sure all files are in the correct directory.")
        return 1
    
    # Check model files
    model_status = check_model_files()
    
    print("\n" + "=" * 60)
    if model_status:
        print("SETUP COMPLETE! Your system is ready.")
    else:
        print("PARTIAL SETUP! Dependencies are installed but the model needs to be trained.")
        print("Run the following command to train the model:")
        print("python loan_approval_predictor.py")
    
    print("\nUsage instructions:")
    print(" 1. Train model: python loan_approval_predictor.py")
    print(" 2. Interactive predictions: python predict_loan_approval.py")
    print(" 3. Batch predictions: python predict_loans_batch.py --generate 100")
    print(" 4. Start API server: python loan_approval_api.py")
    print("=" * 60)
    
    return 0

if __name__ == "__main__":
    sys.exit(main()) 