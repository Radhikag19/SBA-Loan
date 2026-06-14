#!/usr/bin/env python3
"""
Script to run the SBA Loan Prediction API server with proper error handling
"""

import os
import sys
import subprocess
import time
import webbrowser

def check_and_install_flask():
    """Check if Flask is installed, install if needed"""
    try:
        import flask
        return True
    except ImportError:
        print("Flask is not installed. Attempting to install it now...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "flask"])
            print("Flask installed successfully!")
            return True
        except Exception as e:
            print(f"Error installing Flask: {e}")
            print("\nTo manually install Flask, run this command in your terminal:")
            print("pip install flask")
            return False

def check_model_exists():
    """Check if the model file exists"""
    model_path = os.path.join("loan_predictor_model", "loan_approval_model.pkl")
    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        print("You need to train the model first by running:")
        print("python loan_approval_predictor.py")
        return False
    return True

def run_api_server():
    """Run the API server with proper error handling"""
    api_script = "loan_approval_api.py"
    
    # Check if API script exists
    if not os.path.exists(api_script):
        print(f"Error: {api_script} not found!")
        return 1
    
    # Check dependencies
    if not check_and_install_flask():
        return 1
    
    # Check if model exists
    if not check_model_exists():
        user_input = input("Do you want to train the model now? [y/n]: ")
        if user_input.lower() in ['y', 'yes']:
            print("\nTraining model...")
            try:
                subprocess.check_call([sys.executable, "loan_approval_predictor.py"])
                print("Model trained successfully!")
            except Exception as e:
                print(f"Error training model: {e}")
                return 1
        else:
            return 1
    
    # Set port (use 8080 instead of 5000 to avoid conflicts with AirPlay on macOS)
    default_port = 8080
    port = os.environ.get('PORT', str(default_port))
    
    # Set environment variable for Flask app
    os.environ['FLASK_PORT'] = port
    
    # Run the API server
    print(f"\nStarting API server on port {port}...")
    print("Press Ctrl+C to stop the server\n")
    
    # Open browser after a short delay
    def open_browser():
        time.sleep(2)  # Allow server to start
        url = f"http://localhost:{port}"
        print(f"Opening browser to {url}")
        webbrowser.open(url)
    
    # Start browser in a separate thread
    import threading
    browser_thread = threading.Thread(target=open_browser)
    browser_thread.daemon = True
    browser_thread.start()
    
    # Start the server
    try:
        # Try with the specified port first
        subprocess.check_call([sys.executable, api_script])
        return 0
    except subprocess.CalledProcessError as e:
        # If the error message indicates port is in use, try another port
        if "Address already in use" in str(e) or "Port " + port + " is in use" in str(e):
            print(f"\nPort {port} is already in use.")
            # Try a different port
            for alt_port in [8000, 8888, 9000, 5001]:
                print(f"Trying alternative port {alt_port}...")
                os.environ['FLASK_PORT'] = str(alt_port)
                try:
                    subprocess.check_call([sys.executable, api_script])
                    return 0
                except subprocess.CalledProcessError:
                    continue  # Try next port
                
            print("\nFailed to find an available port.")
            print("Please specify a different port by setting the PORT environment variable:")
            print("PORT=8080 python run_api_server.py")
        else:
            print(f"\nError running API server: {e}")
        return 1
    except KeyboardInterrupt:
        print("\nServer stopped by user.")
        return 0
    except Exception as e:
        print(f"\nError running API server: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(run_api_server()) 