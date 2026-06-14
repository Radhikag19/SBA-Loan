#!/usr/bin/env python3
import subprocess
import sys
import os
import importlib.util

def check_package(package_name):
    """Check if a package is installed"""
    spec = importlib.util.find_spec(package_name)
    return spec is not None

def install_package(package_name):
    """Install a package using pip"""
    print(f"Installing {package_name}...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
    print(f"{package_name} installed successfully!")

def check_and_install_required_packages():
    """Check and install required packages"""
    required_packages = [
        "streamlit",
        "pandas",
        "numpy",
        "plotly",
        "matplotlib",
        "seaborn", 
        "pillow", 
        "xgboost",
        "scikit-learn",
        "joblib",
        "requests"
    ]
    
    missing_packages = []
    
    # Check which packages are missing
    for package in required_packages:
        if not check_package(package.split(">=")[0]):  # Handle version specifications
            missing_packages.append(package)
    
    # Install missing packages
    if missing_packages:
        print("The following required packages are not installed:")
        for package in missing_packages:
            print(f"  - {package}")
        
        install_choice = input("Do you want to install them now? (y/n): ").lower()
        if install_choice in ['y', 'yes']:
            for package in missing_packages:
                try:
                    install_package(package)
                except Exception as e:
                    print(f"Error installing {package}: {e}")
                    print("Please try to install it manually with:")
                    print(f"  pip install {package}")
                    return False
        else:
            print("Please install the required packages before running the app.")
            return False
    
    return True

def check_model_files():
    """Check if model files exist"""
    model_dir = 'loan_predictor_model'
    model_file = os.path.join(model_dir, 'loan_approval_model.pkl')
    
    if not os.path.exists(model_dir):
        print(f"Warning: Model directory '{model_dir}' not found.")
        print("You may need to train the model first.")
        create_choice = input("Do you want to create the directory? (y/n): ").lower()
        if create_choice in ['y', 'yes']:
            os.makedirs(model_dir, exist_ok=True)
            print(f"Created directory: {model_dir}")
    
    if not os.path.exists(model_file):
        print(f"Warning: Model file '{model_file}' not found.")
        print("You may need to train the model first by running:")
        print("  python loan_approval_predictor.py")
        return False
    
    return True

def run_streamlit_app():
    """Run the Streamlit app"""
    try:
        print("\n=== Starting Business Loan Approval Predictor App ===\n")
        subprocess.run([sys.executable, "-m", "streamlit", "run", "loan_prediction_app.py"])
    except KeyboardInterrupt:
        print("\nStreamlit app stopped by user.")
    except Exception as e:
        print(f"\nError running Streamlit app: {e}")
        print("Please check that all dependencies are installed correctly.")

def main():
    """Main function to check dependencies and run the app"""
    print("=== Business Loan Approval Predictor ===")
    
    # Check and install required packages
    if not check_and_install_required_packages():
        print("Exiting due to missing dependencies.")
        return
    
    # Check model files
    check_model_files()
    
    # Run the Streamlit app
    run_streamlit_app()

if __name__ == "__main__":
    main() 