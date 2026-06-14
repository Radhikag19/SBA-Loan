import os
import sys
import pandas as pd
import numpy as np
import traceback

# Try to import Flask, and install it if missing
try:
    from flask import Flask, request, jsonify
except ImportError:
    print("Flask is not installed. Attempting to install it now...")
    import subprocess
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "flask"])
        print("Flask installed successfully!")
        from flask import Flask, request, jsonify
    except Exception as e:
        print(f"Error installing Flask: {e}")
        print("\nTo manually install Flask, run this command in your terminal:")
        print("pip install flask")
        print("\nThen run this script again.")
        sys.exit(1)

# Import LoanApprovalPredictor, with error handling
try:
    from loan_approval_predictor import LoanApprovalPredictor
except ImportError as e:
    print(f"Error importing LoanApprovalPredictor: {e}")
    print("Make sure loan_approval_predictor.py is in the same directory as this script.")
    sys.exit(1)

# Load the model at startup
predictor = None

def initialize_model():
    """Initialize the model - used at startup and when model is needed but not loaded"""
    global predictor
    try:
        if predictor is None:
            print("Loading loan prediction model...")
            predictor = LoanApprovalPredictor().load_model()
            print("Model loaded successfully")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        traceback.print_exc()
        return False

# Try to load the model when the module is imported
try:
    initialize_model()
except Exception as e:
    print(f"Warning: Could not initialize model at startup: {e}")
    print("Will try again when handling requests.")

# Create Flask app with model initialization
app = Flask(__name__)

# Use before_request instead of before_first_request
@app.before_request
def ensure_model_loaded():
    """Ensure model is loaded before each request"""
    global predictor
    if predictor is None:
        initialize_model()

@app.route('/health', methods=['GET'])
def health_check():
    """API endpoint for health check"""
    return jsonify({"status": "healthy", "model_loaded": predictor is not None})

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint for loan approval prediction"""
    global predictor
    
    # Ensure model is loaded
    if predictor is None:
        if not initialize_model():
            return jsonify({
                "error": "Model could not be loaded. Please check server logs.",
                "status": "error"
            }), 500
    
    # Get data from request
    try:
        data = request.json
        
        # Validate input data
        required_fields = predictor.feature_names
        missing_fields = [field for field in required_fields if field not in data]
        
        if missing_fields:
            return jsonify({
                "error": f"Missing required fields: {', '.join(missing_fields)}",
                "required_fields": required_fields,
                "status": "error"
            }), 400
        
        # Create DataFrame from input
        loan_application = {field: data[field] for field in required_fields}
        
        # Make prediction
        prediction, probability = predictor.predict_single_application(loan_application)
        
        # Determine approval recommendation
        threshold = data.get('threshold', 0.5)  # Default threshold 0.5
        approval = probability <= threshold
        
        # Prepare response
        result = {
            "predicted_default": int(prediction),
            "default_probability": float(probability),
            "approval_probability": float(1 - probability),
            "recommendation": "APPROVE" if approval else "REJECT",
            "status": "success",
            "threshold_used": threshold
        }
        
        # Add risk factors if rejected
        if not approval:
            risk_factors = []
            if loan_application.get('Term', 0) > 120:
                risk_factors.append("Long loan term (over 10 years)")
            if loan_application.get('SBA_Percent', 0) < 50:
                risk_factors.append("Low SBA guarantee percentage")
            if loan_application.get('NoEmp', 0) < 3:
                risk_factors.append("Small number of employees")
            if loan_application.get('LoanPerEmployee', 0) > 100000:
                risk_factors.append("High loan amount per employee")
            
            result["risk_factors"] = risk_factors
        
        return jsonify(result)
    
    except Exception as e:
        # Return error response
        return jsonify({
            "error": str(e),
            "traceback": traceback.format_exc(),
            "status": "error"
        }), 500

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    """API endpoint for batch prediction"""
    global predictor
    
    # Ensure model is loaded
    if predictor is None:
        if not initialize_model():
            return jsonify({
                "error": "Model could not be loaded. Please check server logs.",
                "status": "error"
            }), 500
    
    # Get data from request
    try:
        data = request.json
        applications = data.get('applications', [])
        threshold = data.get('threshold', 0.5)
        
        if not applications:
            return jsonify({
                "error": "No applications provided",
                "status": "error"
            }), 400
        
        # Validate each application
        required_fields = predictor.feature_names
        results = []
        
        for i, app in enumerate(applications):
            # Check for missing fields
            missing_fields = [field for field in required_fields if field not in app]
            
            if missing_fields:
                results.append({
                    "application_index": i,
                    "error": f"Missing required fields: {', '.join(missing_fields)}",
                    "status": "error"
                })
                continue
            
            # Create application dict with only required fields
            loan_app = {field: app[field] for field in required_fields}
            
            # Make prediction
            try:
                prediction, probability = predictor.predict_single_application(loan_app)
                approval = probability <= threshold
                
                result = {
                    "application_index": i,
                    "predicted_default": int(prediction),
                    "default_probability": float(probability),
                    "approval_probability": float(1 - probability),
                    "recommendation": "APPROVE" if approval else "REJECT",
                    "status": "success"
                }
                
                # Add risk factors if rejected
                if not approval:
                    risk_factors = []
                    if loan_app.get('Term', 0) > 120:
                        risk_factors.append("Long loan term (over 10 years)")
                    if loan_app.get('SBA_Percent', 0) < 50:
                        risk_factors.append("Low SBA guarantee percentage")
                    if loan_app.get('NoEmp', 0) < 3:
                        risk_factors.append("Small number of employees")
                    if loan_app.get('LoanPerEmployee', 0) > 100000:
                        risk_factors.append("High loan amount per employee")
                    
                    result["risk_factors"] = risk_factors
                
                results.append(result)
            
            except Exception as e:
                results.append({
                    "application_index": i,
                    "error": str(e),
                    "status": "error"
                })
        
        # Calculate summary statistics
        success_results = [r for r in results if r["status"] == "success"]
        if success_results:
            approved = sum(1 for r in success_results if r["recommendation"] == "APPROVE")
            rejected = sum(1 for r in success_results if r["recommendation"] == "REJECT")
            
            summary = {
                "total_applications": len(applications),
                "processed_successfully": len(success_results),
                "approved": approved,
                "rejected": rejected,
                "approval_rate": round(approved / len(success_results) * 100, 1) if success_results else 0
            }
        else:
            summary = {
                "total_applications": len(applications),
                "processed_successfully": 0,
                "approved": 0,
                "rejected": 0,
                "approval_rate": 0
            }
        
        return jsonify({
            "results": results,
            "summary": summary,
            "threshold_used": threshold,
            "status": "success"
        })
    
    except Exception as e:
        # Return error response
        return jsonify({
            "error": str(e),
            "traceback": traceback.format_exc(),
            "status": "error"
        }), 500

@app.route('/required_fields', methods=['GET'])
def get_required_fields():
    """API endpoint to get required fields for loan application"""
    global predictor
    
    # Ensure model is loaded
    if predictor is None:
        if not initialize_model():
            return jsonify({
                "error": "Model could not be loaded. Please check server logs.",
                "status": "error"
            }), 500
    
    # Return required fields and descriptions
    field_descriptions = {
        'Term': 'Loan term in months (e.g., 60, 84, 120)',
        'SameState': 'Whether bank and business are in the same state (0=No, 1=Yes)',
        'SBA_Percent': 'SBA guarantee percentage (0-100)',
        'ProcessingTime': 'Loan processing time in days',
        'SBA_Appv': 'SBA approved amount in dollars',
        'UrbanRural': 'Whether business is in urban area (0=Rural, 1=Urban)',
        'GrAppv': 'Gross approved amount in dollars',
        'NoEmp': 'Number of employees',
        'RetainedJob': 'Number of jobs retained',
        'LoanPerEmployee': 'Loan amount per employee (GrAppv / NoEmp)'
    }
    
    fields = []
    for field in predictor.feature_names:
        fields.append({
            'name': field,
            'description': field_descriptions.get(field, 'No description available'),
            'required': True
        })
    
    return jsonify({
        "required_fields": fields,
        "status": "success"
    })

@app.route('/', methods=['GET'])
def index():
    """API root endpoint with usage instructions"""
    return jsonify({
        "name": "SBA Loan Approval Prediction API",
        "endpoints": {
            "/health": "GET - Check if API is healthy",
            "/predict": "POST - Predict approval for a single loan application",
            "/predict_batch": "POST - Predict approval for multiple loan applications",
            "/required_fields": "GET - Get required fields for loan applications"
        },
        "sample_usage": {
            "predict": {
                "method": "POST",
                "url": "/predict",
                "body": {
                    "Term": 84.0,
                    "SameState": 1,
                    "SBA_Percent": 75.0,
                    "ProcessingTime": 30.0,
                    "SBA_Appv": 150000.0,
                    "UrbanRural": 1,
                    "GrAppv": 200000.0,
                    "NoEmp": 10,
                    "RetainedJob": 5,
                    "LoanPerEmployee": 20000.0,
                    "threshold": 0.5
                }
            }
        },
        "status": "success"
    })

if __name__ == '__main__':
    # Get port from environment variable or use 8080 as default (avoiding 5000 due to AirPlay on macOS)
    port = int(os.environ.get('FLASK_PORT', os.environ.get('PORT', 2000)))
    
    # Load model at startup
    if initialize_model():
        print(f"Starting API server on port {port}...")
    else:
        print("WARNING: Starting server without model loaded. Will try loading on first request.")
    
    # Run the Flask app
    app.run(host='0.0.0.0', port=port, debug=False) 