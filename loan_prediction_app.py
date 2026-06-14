import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
import time
import requests
import json
from loan_approval_predictor import LoanApprovalPredictor
import os
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

# Set page configuration
st.set_page_config(
    page_title="Business Loan Approval System",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #0f52ba;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: 800;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #1e3d59;
        margin-bottom: 1rem;
        font-weight: 600;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
    .prediction-approval {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
    }
    .prediction-rejection {
        background-color: #f8d7da;
        border: 1px solid #f5c6cb;
    }
    .prediction-result {
        font-size: 2rem;
        font-weight: bold;
        text-align: center;
    }
    .approval {
        color: #28a745;
    }
    .rejection {
        color: #dc3545;
    }
    .feature-importance {
        margin-top: 2rem;
        padding: 1rem;
        border-radius: 5px;
        background-color: #f8f9fa;
    }
    .stProgress > div > div > div > div {
        background-color: #0f52ba;
    }
    .stSlider > div > div > div > div {
        color: #0f52ba;
    }
    .info-box {
        background-color: #e7f5ff;
        border-radius: 5px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .sidebar-header {
        font-size: 1.2rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize the predictor
@st.cache_resource
def load_predictor():
    try:
        return LoanApprovalPredictor().load_model()
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

predictor = load_predictor()

# Sidebar content
with st.sidebar:
    st.markdown("<div class='sidebar-header'>Navigation</div>", unsafe_allow_html=True)
    page = st.radio("", ["Loan Application", "Batch Processing", "About"])
    
    st.markdown("<div class='sidebar-header'>About This App</div>", unsafe_allow_html=True)
    st.markdown("""
    This application uses machine learning to predict whether a business loan should be approved based on various factors.
    
    The model has been trained on historical SBA loan data and can help lenders make data-driven decisions.
    """)
    
    st.markdown("<div class='sidebar-header'>Model Information</div>", unsafe_allow_html=True)
    st.markdown("""
    - **Algorithm**: XGBoost
    - **Features**: Term, SameState, SBA_Percent, ProcessingTime, SBA_Appv, UrbanRural, GrAppv, NoEmp, RetainedJob, LoanPerEmployee
    """)

# Function to display the loan application form
def show_loan_application():
    st.markdown("<h1 class='main-header'>Business Loan Approval Predictor</h1>", unsafe_allow_html=True)
    st.markdown("<div class='info-box'>Complete the form below to predict loan approval probability.</div>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("<h2 class='sub-header'>Loan Details</h2>", unsafe_allow_html=True)
        
        term = st.slider("Loan Term (months)", min_value=12, max_value=300, value=60, step=12,
                        help="Duration of the loan in months. Common terms are 60, 84, or 120 months.")
        
        same_state = st.radio("Is the bank in the same state as the business?", ["Yes", "No"], 
                             help="Whether the lending bank is in the same state as the business.")
        
        sba_percent = st.slider("SBA Guarantee Percentage (%)", min_value=0, max_value=100, value=75, step=5,
                              help="The percentage of the loan guaranteed by the SBA.")
        
        processing_time = st.slider("Processing Time (days)", min_value=1, max_value=180, value=30, step=1,
                                  help="The time taken to process the loan application.")
        
        sba_appv = st.number_input("SBA Approved Amount ($)", min_value=1000, max_value=10000000, value=100000, step=10000,
                                 help="The amount approved by the SBA.")
        
    with col2:
        st.markdown("<h2 class='sub-header'>Business Details</h2>", unsafe_allow_html=True)
        
        urban_rural = st.radio("Is the business in an urban area?", ["Yes", "No"],
                              help="Whether the business is located in an urban area.")
        
        gr_appv = st.number_input("Gross Approved Amount ($)", min_value=1000, max_value=10000000, value=150000, step=10000,
                                help="The total loan amount approved.")
        
        no_emp = st.number_input("Number of Employees", min_value=1, max_value=10000, value=10, step=1,
                               help="The number of employees in the business.")
        
        retained_job = st.number_input("Number of Jobs Retained", min_value=0, max_value=10000, value=5, step=1,
                                     help="The number of jobs retained as a result of this loan.")
        
        # Calculate Loan Per Employee automatically
        loan_per_employee = gr_appv / max(1, no_emp)
        st.metric("Loan Per Employee", f"${loan_per_employee:,.2f}", 
                 help="The loan amount per employee. Lower values are generally preferred.")
    
    # Prepare data in the format needed for prediction
    application_data = {
        'Term': term,
        'SameState': 1 if same_state == "Yes" else 0,
        'SBA_Percent': sba_percent,
        'ProcessingTime': processing_time,
        'SBA_Appv': sba_appv,
        'UrbanRural': 1 if urban_rural == "Yes" else 0,
        'GrAppv': gr_appv,
        'NoEmp': no_emp,
        'RetainedJob': retained_job,
        'LoanPerEmployee': loan_per_employee
    }
    
    # Prediction button
    if st.button("Predict Loan Approval", type="primary", use_container_width=True):
        with st.spinner("Analyzing loan application..."):
            time.sleep(1)  # Simulate processing time
            
            # Make prediction
            prediction, probability = predictor.predict_single_application(application_data)
            
            # Determine approval
            approval = probability < 0.3  # Using a threshold of 0.3 (can be adjusted)
            
            # Display result
            if approval:
                st.markdown("<div class='prediction-box prediction-approval'>", unsafe_allow_html=True)
                st.markdown("<p class='prediction-result approval'>✅ RECOMMENDED FOR APPROVAL</p>", unsafe_allow_html=True)
            else:
                st.markdown("<div class='prediction-box prediction-rejection'>", unsafe_allow_html=True)
                st.markdown("<p class='prediction-result rejection'>⚠️ NOT RECOMMENDED FOR APPROVAL</p>", unsafe_allow_html=True)
            
            # Show probabilities
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Default Probability", f"{probability:.2%}")
            with col2:
                st.metric("Repayment Probability", f"{1-probability:.2%}")
            
            # Risk factors
            if not approval:
                st.markdown("### Potential Risk Factors:")
                risk_factors = []
                
                if term > 120:
                    risk_factors.append("Long loan term (over 10 years)")
                if sba_percent < 50:
                    risk_factors.append("Low SBA guarantee percentage")
                if no_emp < 3:
                    risk_factors.append("Small number of employees")
                if loan_per_employee > 100000:
                    risk_factors.append("High loan amount per employee")
                
                if risk_factors:
                    for factor in risk_factors:
                        st.markdown(f"- {factor}")
                else:
                    st.markdown("- No specific risk factors identified, but overall risk profile is high")
                
                # Recommendations for improvement
                st.markdown("### Recommendations to Improve Approval Chances:")
                if term > 120:
                    st.markdown("- Consider reducing the loan term to 120 months or less")
                if sba_percent < 50:
                    st.markdown("- Increase the SBA guarantee percentage to at least 50%")
                if loan_per_employee > 100000:
                    st.markdown("- Reduce the loan amount or increase the number of employees")
            
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Visualization of factors
            st.markdown("<h2 class='sub-header'>Loan Application Assessment</h2>", unsafe_allow_html=True)
            
            # Feature importance radar chart
            categories = ['Term', 'SBA Guarantee', 'Processing Time', 'Business Size', 'Loan Amount']
            feature_values = [
                min(100, term/120*100),  # Term
                sba_percent,  # SBA Guarantee
                min(100, (180-processing_time)/180*100),  # Processing Time (reversed)
                min(100, no_emp/50*100),  # Business Size
                max(0, 100-(loan_per_employee/200000*100))  # Loan Amount (reversed)
            ]
            
            fig = go.Figure()
            
            fig.add_trace(go.Scatterpolar(
                r=feature_values,
                theta=categories,
                fill='toself',
                name='Application Metrics',
                line_color='#0f52ba'
            ))
            
            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 100]
                    )),
                showlegend=False,
                height=450
            )
            
            st.plotly_chart(fig, use_container_width=True)

# Function to display batch processing
def show_batch_processing():
    st.markdown("<h1 class='main-header'>Batch Loan Processing</h1>", unsafe_allow_html=True)
    st.markdown("<div class='info-box'>Upload a CSV file with multiple loan applications for batch processing.</div>", unsafe_allow_html=True)
    
    # Upload file
    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.write("Preview of uploaded data:")
        st.dataframe(df.head())
        
        # Check if required columns exist
        required_columns = ['Term', 'SameState', 'SBA_Percent', 'ProcessingTime', 'SBA_Appv', 
                           'UrbanRural', 'GrAppv', 'NoEmp', 'RetainedJob']
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            st.error(f"Missing required columns: {', '.join(missing_columns)}")
        else:
            # Calculate LoanPerEmployee if not present
            if 'LoanPerEmployee' not in df.columns:
                df['LoanPerEmployee'] = df['GrAppv'] / df['NoEmp'].replace(0, 1)
            
            # Process batch button
            if st.button("Process Batch", type="primary"):
                with st.spinner("Processing batch applications..."):
                    # Create progress bar
                    progress_bar = st.progress(0)
                    
                    # Process each application
                    results = []
                    for i, row in df.iterrows():
                        # Make prediction
                        application_data = row.to_dict()
                        prediction, probability = predictor.predict_single_application(application_data)
                        
                        # Determine approval
                        approval = probability < 0.3
                        
                        # Store result
                        results.append({
                            'Application_ID': i + 1,
                            'Default_Probability': probability,
                            'Repayment_Probability': 1 - probability,
                            'Recommendation': "APPROVE" if approval else "REJECT"
                        })
                        
                        # Update progress
                        progress_bar.progress((i + 1) / len(df))
                        time.sleep(0.01)  # Small delay for visual effect
                    
                    # Create results dataframe
                    results_df = pd.DataFrame(results)
                    
                    # Merge with original data
                    full_results = pd.concat([df, results_df], axis=1)
                    
                    # Display results
                    st.success(f"Processed {len(df)} applications")
                    st.dataframe(full_results)
                    
                    # Download link
                    csv = full_results.to_csv(index=False)
                    st.download_button(
                        label="Download Results CSV",
                        data=csv,
                        file_name="loan_predictions_results.csv",
                        mime="text/csv"
                    )
                    
                    # Show summary statistics
                    st.markdown("<h2 class='sub-header'>Batch Processing Summary</h2>", unsafe_allow_html=True)
                    
                    approval_count = sum(1 for result in results if result['Recommendation'] == "APPROVE")
                    rejection_count = len(results) - approval_count
                    approval_rate = approval_count / len(results) * 100
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Applications", len(results))
                    with col2:
                        st.metric("Approved", approval_count)
                    with col3:
                        st.metric("Rejected", rejection_count)
                    
                    # Approval rate visualization
                    fig = go.Figure(go.Indicator(
                        mode = "gauge+number",
                        value = approval_rate,
                        title = {'text': "Approval Rate (%)"},
                        gauge = {
                            'axis': {'range': [0, 100]},
                            'bar': {'color': "#0f52ba"},
                            'steps': [
                                {'range': [0, 50], 'color': "#f8d7da"},
                                {'range': [50, 75], 'color': "#fff3cd"},
                                {'range': [75, 100], 'color': "#d4edda"}
                            ]
                        }
                    ))
                    
                    fig.update_layout(height=300)
                    st.plotly_chart(fig, use_container_width=True)
                    
                    # Distribution of default probabilities
                    st.markdown("<h3>Distribution of Default Probabilities</h3>", unsafe_allow_html=True)
                    fig = px.histogram(
                        results_df, 
                        x='Default_Probability',
                        nbins=20,
                        labels={'Default_Probability': 'Default Probability'},
                        color_discrete_sequence=['#0f52ba']
                    )
                    fig.update_layout(height=350)
                    st.plotly_chart(fig, use_container_width=True)

# Function to show about page
def show_about():
    st.markdown("<h1 class='main-header'>About the Loan Approval System</h1>", unsafe_allow_html=True)
    
    st.markdown("""
    ### How It Works
    
    This Loan Approval Prediction System uses machine learning to analyze business loan applications and predict the likelihood of default. The system provides recommendations to help lenders make data-driven decisions.
    
    ### Key Features
    
    - **Individual Loan Assessment**: Analyze single loan applications with detailed risk assessment
    - **Batch Processing**: Process multiple applications at once
    - **Risk Factor Analysis**: Identify specific factors contributing to higher risk
    - **Visualization**: Interactive charts to visualize application metrics
    
    ### Model Information
    
    The prediction model is based on XGBoost, a state-of-the-art machine learning algorithm. It has been trained on historical SBA loan data and can predict the probability of loan default with high accuracy.
    
    ### Important Factors
    
    The following factors significantly impact loan approval:
    
    1. **Loan Term**: Shorter loan terms generally have lower risk
    2. **SBA Guarantee Percentage**: Higher guarantee percentages reduce risk
    3. **Business Size**: Businesses with more employees tend to be more stable
    4. **Loan Per Employee Ratio**: Lower amounts per employee indicate better resource utilization
    5. **Processing Time**: Faster processing may indicate less complexity
    """)
    
    # Display feature importance chart
    if predictor:
        try:
            feature_importance = predictor.feature_importance()
            if feature_importance is not None:
                st.markdown("<h2 class='sub-header'>Feature Importance</h2>", unsafe_allow_html=True)
                
                # Create horizontal bar chart
                fig = px.bar(
                    x=feature_importance['importance'],
                    y=feature_importance['feature'],
                    orientation='h',
                    labels={'x': 'Importance', 'y': 'Feature'},
                    title='Model Feature Importance',
                    color=feature_importance['importance'],
                    color_continuous_scale='Blues'
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
        except:
            st.info("Feature importance information not available")

# Main app logic
if page == "Loan Application":
    show_loan_application()
elif page == "Batch Processing":
    show_batch_processing()
else:  # About
    show_about()

# Footer
st.markdown("---")
st.markdown("© 2023 Business Loan Approval System | Created with Streamlit") 