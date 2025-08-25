import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import uuid     
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Smart Loan Recovery System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>

    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        background: linear-gradient(90deg, #1f77b4, #ff7f0e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 0.5rem 0;
    }
    
    .risk-high {
        background: linear-gradient(135deg, #ff6b6b, #ee5a52);
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        text-align: center;
        font-weight: bold;
    }
    
    .risk-medium {
        background: linear-gradient(135deg, #feca57, #ff9ff3);
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        text-align: center;
        font-weight: bold;
    }
    
    .risk-low {
        background: linear-gradient(135deg, #48cab2, #a8e6cf);
        color: white;
        padding: 0.5rem;
        border-radius: 5px;
        text-align: center;
        font-weight: bold;
    }
    
    .stTab {
        font-size: 2rem;
        font-weight: bold;
    }
    
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 10px 20px rgba(0,0,0,0.1);
    }
    
    .strategy-box {
        background: linear-gradient(135deg, #2c3e50, #3498db);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
        border-left: 5px solid #3498db;
    }
    
    .feature-section {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        border: 1px solid #e9ecef;
    }
</style>
""", unsafe_allow_html=True)

# Expected Features for ML Model (exactly 23 features)
EXPECTED_FEATURES = [
    'Age', 'Gender', 'Employment_Type', 'Monthly_Income', 'Num_Dependents',
    'Loan_Amount', 'Loan_Tenure', 'Interest_Rate', 'Loan_Type', 'Collateral_Value',
    'Outstanding_Loan_Amount', 'Monthly_EMI', 'Payment_History', 'Num_Missed_Payments',
    'Days_Past_Due', 'Recovery_Status', 'Collection_Attempts', 'Collection_Method',
    'Legal_Action_Taken', 'debt_to_income_ratio', 'miss_rate', 'collateral_to_loan_ratio',
    'emi_to_income_ratio'
]

# Load ML Models
@st.cache_resource
def load_models():
    try:
        xgb_model = joblib.load("xgb_loan_recovery_model.pkl")
        scaler = joblib.load("scaler.pkl")
        segmentation_model = joblib.load("customer_segmentation_model.pkl")
        return xgb_model, scaler, segmentation_model, True
    except Exception as e:
        st.error(f"❌ Error loading models: {e}")
        return None, None, None, False

# Initialize session state
def init_session_state():
    if "applications" not in st.session_state:
        st.session_state.applications = []
    if "predictions" not in st.session_state:
        st.session_state.predictions = []

# Calculate derived features
def calculate_derived_features(data):
    """Calculate derived features for ML model"""
    derived_data = data.copy()
    
    # Calculate derived ratios
    derived_data['debt_to_income_ratio'] = derived_data['Outstanding_Loan_Amount'] / max(derived_data['Monthly_Income'], 1)
    derived_data['miss_rate'] = derived_data['Num_Missed_Payments'] / max(derived_data['Loan_Tenure'], 1)
    derived_data['collateral_to_loan_ratio'] = derived_data['Collateral_Value'] / max(derived_data['Loan_Amount'], 1)
    derived_data['emi_to_income_ratio'] = derived_data['Monthly_EMI'] / max(derived_data['Monthly_Income'], 1)
    
    return derived_data

# Encode categorical features
def encode_categorical_features(df):
    """Encode categorical features for ML prediction"""
    df_encoded = df.copy()
    
    # Encode categorical variables
    if 'Gender' in df_encoded.columns:
        df_encoded['Gender'] = df_encoded['Gender'].map({'Male': 1, 'Female': 0}).fillna(0)
    
    if 'Employment_Type' in df_encoded.columns:
        df_encoded['Employment_Type'] = df_encoded['Employment_Type'].map({
            'Salaried': 2, 'Self-Employed': 1, 'Unemployed': 0
        }).fillna(1)
    
    if 'Loan_Type' in df_encoded.columns:
        df_encoded['Loan_Type'] = df_encoded['Loan_Type'].map({
            'Personal': 0, 'Home': 1, 'Car': 2, 'Education': 3
        }).fillna(0)
    
    if 'Recovery_Status' in df_encoded.columns:
        df_encoded['Recovery_Status'] = df_encoded['Recovery_Status'].map({
            'Ongoing': 1, 'Completed': 2, 'Default': 0
        }).fillna(1)
    
    if 'Collection_Method' in df_encoded.columns:
        df_encoded['Collection_Method'] = df_encoded['Collection_Method'].map({
            'Phone': 0, 'Visit': 1, 'Email': 2
        }).fillna(0)
    
    if 'Legal_Action_Taken' in df_encoded.columns:
        df_encoded['Legal_Action_Taken'] = df_encoded['Legal_Action_Taken'].map({
            'Yes': 1, 'No': 0
        }).fillna(0)
    
    # Ensure all expected features are present
    for feature in EXPECTED_FEATURES:
        if feature not in df_encoded.columns:
            df_encoded[feature] = 0
    
    # Reorder columns to match training data
    df_encoded = df_encoded.reindex(columns=EXPECTED_FEATURES, fill_value=0)
    return df_encoded

# Get recovery strategy
def get_recovery_strategy(risk_level, risk_score, customer_data):
    """Generate recovery strategy based on risk assessment"""
    if risk_level == "Low Risk":
        return "✅ Standard follow-up: Send automated payment reminders and maintain regular contact."
    elif risk_level == "Medium Risk":
        return "⚠️ Enhanced monitoring: Increase contact frequency, offer payment restructuring options, and consider incentives."
    else:  # High Risk
        if customer_data.get('Collateral_Value', 0) > customer_data.get('Outstanding_Loan_Amount', 0):
            return "🚨 Priority action: Initiate collateral evaluation and consider legal proceedings if necessary."
        else:
            return "🚨 Intensive recovery: Deploy specialized recovery team, negotiate payment plans, and escalate to legal if needed."

# Main application
def main():
    # Load models
    xgb_model, scaler, segmentation_model, models_loaded = load_models()
    
    # Initialize session state
    init_session_state()
    
    # Header
    st.markdown('<h1 class="main-header">🧠 Smart Loan Recovery System</h1>', unsafe_allow_html=True)
    st.markdown(
        """
        <div style='text-align: center; font-size: 2rem; color: black; margin-bottom: 2rem;'>
            AI-Powered Risk Assessment & Recovery Strategy Platform
        </div>
        """, 
        unsafe_allow_html=True
    )
    

    # Create tabs
    tab1, tab2, tab3= st.tabs(["🎯 Risk Assessment", "📊 Dashboard", "📋 Applications"])
    
    # Tab 1: Risk Assessment
    with tab1:
        st.header("🎯 Loan Risk Assessment")
        st.markdown("Enter customer and loan details to assess default risk and generate recovery strategy.")
        
        with st.form("risk_assessment_form"):
            # Personal Information Section
            st.markdown('<div class="feature-section">', unsafe_allow_html=True)
            st.subheader("👤 Personal Information")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                age = st.number_input("Age", min_value=18, max_value=100, value=30)
                gender = st.selectbox("Gender", ["Male", "Female"])
                employment_type = st.selectbox("Employment Type", ["Salaried", "Self-Employed", "Unemployed"])
            
            with col2:
                monthly_income = st.number_input("Monthly Income ($)", min_value=0.0, value=5000.0, step=100.0)
                num_dependents = st.number_input("Number of Dependents", min_value=0, max_value=20, value=1)
            
            with col3:
                monthly_emi = st.number_input("Monthly EMI ($)", min_value=0.0, value=2000.0, step=50.0)
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Loan Information Section
            st.markdown('<div class="feature-section">', unsafe_allow_html=True)
            st.subheader("💰 Loan Information")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                loan_amount = st.number_input("Loan Amount ($)", min_value=0.0, value=20000.0, step=1000.0)
                loan_tenure = st.number_input("Loan Tenure (Months)", min_value=1, max_value=360, value=36)
                interest_rate = st.number_input("Interest Rate (%)", min_value=0.0, max_value=50.0, value=10.0, step=0.1)
            
            with col2:
                loan_type = st.selectbox("Loan Type", ["Personal", "Home", "Car", "Education"])
                outstanding_amount = st.number_input("Outstanding Loan Amount ($)", min_value=0.0, value=5000.0, step=100.0)
                collateral_value = st.number_input("Collateral Value ($)", min_value=0.0, value=50000.0, step=1000.0)
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Recovery Information Section
            st.markdown('<div class="feature-section">', unsafe_allow_html=True)
            st.subheader("🔄 Recovery Information")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                payment_history = st.slider("Payment History Score", 0.0, 1.0, 0.8, step=0.1)
                num_missed_payments = st.number_input("Number of Missed Payments", min_value=0, max_value=50, value=1)
                days_past_due = st.number_input("Days Past Due", min_value=0, max_value=365, value=5)
            
            with col2:
                recovery_status = st.selectbox("Recovery Status", ["Ongoing", "Completed", "Default"])
                collection_attempts = st.number_input("Collection Attempts", min_value=0, max_value=50, value=2)
                collection_method = st.selectbox("Collection Method", ["Phone", "Visit", "Email"])
            
            with col3:
                legal_action = st.selectbox("Legal Action Taken", ["Yes", "No"])
            
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Submit button
            submitted = st.form_submit_button("🎯 Assess Risk & Generate Strategy", use_container_width=True)
            
            if submitted and models_loaded and xgb_model is not None:
                # Prepare data
                input_data = {
                    'Age': age,
                    'Gender': gender,
                    'Employment_Type': employment_type,
                    'Monthly_Income': monthly_income,
                    'Num_Dependents': num_dependents,
                    'Loan_Amount': loan_amount,
                    'Loan_Tenure': loan_tenure,
                    'Interest_Rate': interest_rate,
                    'Loan_Type': loan_type,
                    'Collateral_Value': collateral_value,
                    'Outstanding_Loan_Amount': outstanding_amount,
                    'Monthly_EMI': monthly_emi,
                    'Payment_History': payment_history,
                    'Num_Missed_Payments': num_missed_payments,
                    'Days_Past_Due': days_past_due,
                    'Recovery_Status': recovery_status,
                    'Collection_Attempts': collection_attempts,
                    'Collection_Method': collection_method,
                    'Legal_Action_Taken': legal_action
                }
                
                # Calculate derived features
                processed_data = calculate_derived_features(input_data)
                
                # Create DataFrame and encode
                df = pd.DataFrame([processed_data])
                df_encoded = encode_categorical_features(df)
                
                try:
                    # Make prediction
                    risk_prob = xgb_model.predict_proba(df_encoded)[0][1]
                    risk_score = float(risk_prob * 100)
                    
                    # Determine risk level
                    if risk_score < 33:
                        risk_level = "Low Risk"
                        risk_class = "risk-low"
                    elif risk_score < 66:
                        risk_level = "Medium Risk"
                        risk_class = "risk-medium"
                    else:
                        risk_level = "High Risk"
                        risk_class = "risk-high"
                    
                    recovery_probability = max(0, 100 - risk_score)
                    recommended_strategy = get_recovery_strategy(risk_level, risk_score, processed_data)
                    
                    # Store application
                    application_id = str(uuid.uuid4())
                    application_data = {
                        "id": application_id,
                        "timestamp": datetime.now(),
                        "risk_score": risk_score,
                        "risk_level": risk_level,
                        "recovery_probability": recovery_probability,
                        "strategy": recommended_strategy,
                        **input_data
                    }
                    
                    st.session_state.applications.append(application_data)
                    
                    # Display results
                    st.markdown(
                        f"""
                        <div class="prediction-card">
                            <h3>🎯 Risk Assessment Results</h3>
                            <div style="display: flex; justify-content: space-between; align-items: center; margin: 1rem 0;">
                                <div>
                                    <div class="{risk_class}" style="display: inline-block; margin-right: 1rem;">
                                        {risk_level}
                                    </div>
                                    <strong>Risk Score: {risk_score:.2f}%</strong>
                                </div>
                                <div style="text-align: right;">
                                    <div>Recovery Probability</div>
                                    <div style="font-size: 1.5rem; font-weight: bold; color: #4CAF50;">
                                        {recovery_probability:.2f}%
                                    </div>
                                </div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    
                    # Progress bar for risk score
                    progress_color = "#ff6b6b" if risk_score > 66 else "#feca57" if risk_score > 33 else "#48cab2"
                    st.progress(risk_score / 100)
                    
                    # Strategy recommendation
                    st.markdown(
                        f"""
                        <div class="strategy-box">
                            <h4>💡 Recommended Recovery Strategy</h4>
                            <p>{recommended_strategy}</p>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
                    
                    st.success(f"✅ Application {application_id[:8]} processed successfully!")
                    
                except Exception as e:
                    st.error(f"❌ Error making prediction: {str(e)}")
            
            elif submitted:
                st.error("❌ ML models not available. Cannot make prediction.")
    
    # Tab 2: Dashboard
    with tab2:
        st.header("📊 Dashboard & Analytics")
        
        if st.session_state.applications:
            applications_df = pd.DataFrame(st.session_state.applications)
            
            # Key Metrics
            st.subheader("📈 Key Metrics")
            col1, col2, col3, col4 = st.columns(4)
            
            total_applications = len(applications_df)
            high_risk_count = len(applications_df[applications_df['risk_level'] == 'High Risk'])
            medium_risk_count = len(applications_df[applications_df['risk_level'] == 'Medium Risk'])
            low_risk_count = len(applications_df[applications_df['risk_level'] == 'Low Risk'])
            avg_risk_score = applications_df['risk_score'].mean()
            total_loan_amount = applications_df['Loan_Amount'].sum()
            avg_recovery_prob = applications_df['recovery_probability'].mean()
            
            with col1:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <h3>{total_applications}</h3>
                        <p>Total Applications</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            with col2:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <h3>{high_risk_count}</h3>
                        <p>High Risk Cases</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            with col3:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <h3>{avg_risk_score:.1f}%</h3>
                        <p>Avg Risk Score</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            with col4:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <h3>${total_loan_amount:,.0f}</h3>
                        <p>Total Loan Amount</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            
            st.markdown("---")
            
            # Charts
            col1, col2 = st.columns(2)
            
            with col1:
                # Risk Distribution Pie Chart
                risk_counts = applications_df['risk_level'].value_counts()
                fig_pie = px.pie(
                    values=risk_counts.values,
                    names=risk_counts.index,
                    title="Risk Level Distribution",
                    color_discrete_map={
                        'Low Risk': '#48cab2',
                        'Medium Risk': '#feca57',
                        'High Risk': '#ff6b6b'
                    }
                )
                fig_pie.update_layout(height=400)
                st.plotly_chart(fig_pie, use_container_width=True)
            
            with col2:
                # Risk Score Distribution Histogram
                fig_hist = px.histogram(
                    applications_df,
                    x='risk_score',
                    nbins=20,
                    title="Risk Score Distribution",
                    color_discrete_sequence=['#667eea']
                )
                fig_hist.update_layout(height=400)
                st.plotly_chart(fig_hist, use_container_width=True)
            
            # Additional Charts
            col1, col2 = st.columns(2)
            
            with col1:
                # Loan Amount vs Risk Score Scatter
                fig_scatter = px.scatter(
                    applications_df,
                    x='Loan_Amount',
                    y='risk_score',
                    color='risk_level',
                    size='recovery_probability',
                    title="Loan Amount vs Risk Score",
                    color_discrete_map={
                        'Low Risk': '#48cab2',
                        'Medium Risk': '#feca57',
                        'High Risk': '#ff6b6b'
                    }
                )
                fig_scatter.update_layout(height=400)
                st.plotly_chart(fig_scatter, use_container_width=True)
            
            with col2:
                # Recovery Probability by Employment Type
                fig_box = px.box(
                    applications_df,
                    x='Employment_Type',
                    y='recovery_probability',
                    color='Employment_Type',
                    title="Recovery Probability by Employment Type"
                )
                fig_box.update_layout(height=400)
                st.plotly_chart(fig_box, use_container_width=True)
            
        else:
            st.info("📝 No applications submitted yet. Go to the Risk Assessment tab to create your first assessment!")
    
    # Tab 3: Applications
    with tab3:
        st.header("📋 All Applications")
        
        if st.session_state.applications:
            applications_df = pd.DataFrame(st.session_state.applications)
            
            # Search and filter options
            col1, col2, col3 = st.columns(3)
            
            with col1:
                risk_filter = st.multiselect(
                    "Filter by Risk Level",
                    options=applications_df['risk_level'].unique(),
                    default=applications_df['risk_level'].unique()
                )
            
            with col2:
                employment_filter = st.multiselect(
                    "Filter by Employment Type",
                    options=applications_df['Employment_Type'].unique(),
                    default=applications_df['Employment_Type'].unique()
                )
            
            with col3:
                loan_type_filter = st.multiselect(
                    "Filter by Loan Type",
                    options=applications_df['Loan_Type'].unique(),
                    default=applications_df['Loan_Type'].unique()
                )
            
            # Apply filters
            filtered_df = applications_df[
                (applications_df['risk_level'].isin(risk_filter)) &
                (applications_df['Employment_Type'].isin(employment_filter)) &
                (applications_df['Loan_Type'].isin(loan_type_filter))
            ]
            
            st.subheader(f"📊 Showing {len(filtered_df)} of {len(applications_df)} applications")
            
            # Display applications
            for idx, app in filtered_df.iterrows():
                with st.expander(f"Application {app['id'][:8]} - {app['risk_level']} ({app['risk_score']:.1f}%)"):
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.write("**Personal Info:**")
                        st.write(f"Age: {app['Age']}")
                        st.write(f"Gender: {app['Gender']}")
                        st.write(f"Employment: {app['Employment_Type']}")
                        st.write(f"Income: ${app['Monthly_Income']:,.0f}")
                        st.write(f"Dependents: {app['Num_Dependents']}")
                    
                    with col2:
                        st.write("**Loan Details:**")
                        st.write(f"Loan Amount: ${app['Loan_Amount']:,.0f}")
                        st.write(f"Loan Type: {app['Loan_Type']}")
                        st.write(f"Tenure: {app['Loan_Tenure']} months")
                        st.write(f"Interest Rate: {app['Interest_Rate']}%")
                        st.write(f"Monthly EMI: ${app['Monthly_EMI']:,.0f}")
                    
                    with col3:
                        st.write("**Risk Assessment:**")
                        risk_color = "#ff6b6b" if app['risk_level'] == "High Risk" else "#feca57" if app['risk_level'] == "Medium Risk" else "#48cab2"
                        st.markdown(f"<div style='background:{risk_color}; padding:0.5rem; border-radius:5px; color:white; text-align:center; font-weight:bold;'>{app['risk_level']}</div>", unsafe_allow_html=True)
                        st.write(f"Risk Score: {app['risk_score']:.2f}%")
                        st.write(f"Recovery Probability: {app['recovery_probability']:.2f}%")
                        st.write(f"Missed Payments: {app['Num_Missed_Payments']}")
                    
                    st.markdown("**Recovery Strategy:**")
                    st.info(app['strategy'])
            
            # Export functionality
            if st.button("📥 Export Applications to CSV"):
                csv = filtered_df.to_csv(index=False)
                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name=f"loan_applications_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv"
                )
        
        else:
            st.info("📝 No applications found. Create your first risk assessment in the Risk Assessment tab!")
    
   

    
    if st.session_state.applications:
        applications_df = pd.DataFrame(st.session_state.applications)
        high_risk = len(applications_df[applications_df['risk_level'] == 'High Risk'])
        st.sidebar.metric("High Risk Cases", high_risk)
        
        avg_risk = applications_df['risk_score'].mean()
        st.sidebar.metric("Avg Risk Score", f"{avg_risk:.1f}%")
    
    st.sidebar.markdown("---")
    
   
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #666; padding: 2rem;'>
            <p>Smart Loan Recovery System v1.0 | Powered by XGBoost & Streamlit</p>
            <p>🧠 AI-Powered Risk Assessment | 📊 Real-time Analytics | 💡 Smart Recovery Strategies</p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()