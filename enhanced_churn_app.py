"""
Enhanced Customer Churn Prediction Application
Multi-page Streamlit app with comprehensive features - Clean Version
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import time
import warnings
warnings.filterwarnings('ignore')

# Try to import streamlit_option_menu, fallback to selectbox if not available
try:
    from streamlit_option_menu import option_menu
    OPTION_MENU_AVAILABLE = True
except ImportError:
    OPTION_MENU_AVAILABLE = False
    st.warning("⚠️ streamlit-option-menu not found. Using basic navigation. Install with: pip install streamlit-option-menu")

# Import custom modules
from config import STREAMLIT_CONFIG
from data_preprocessing import DataPreprocessor, get_data_quality_report
from models import ModelTrainer
from visualizations import ChurnVisualizer, create_dashboard_summary

# Configure page
st.set_page_config(
    page_title=STREAMLIT_CONFIG['page_title'],
    page_icon=STREAMLIT_CONFIG['page_icon'],
    layout=STREAMLIT_CONFIG['layout'],
    initial_sidebar_state=STREAMLIT_CONFIG['initial_sidebar_state']
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    .success-box {
        padding: 1rem;
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        color: #155724;
    }
    .warning-box {
        padding: 1rem;
        background-color: #fff3cd;
        border: 1px solid #ffeaa7;
        border-radius: 5px;
        color: #856404;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
    # Clear cache when starting fresh
    st.cache_data.clear()

@st.cache_data
def load_and_prepare_data():
    """Load and prepare data with caching"""
    preprocessor = DataPreprocessor()
    df = preprocessor.load_data()
    X_train, X_test, y_train, y_test, X_full, y_full = preprocessor.prepare_data(df)
    return df, preprocessor, X_train, X_test, y_train, y_test, X_full, y_full

def main():
    # Sidebar navigation
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/000000/analytics.png", width=80)
        st.title("Navigation")
        
        # Use option_menu if available, otherwise use selectbox
        if OPTION_MENU_AVAILABLE:
            selected = option_menu(
                menu_title=None,
                options=["🏠 Dashboard", "📊 Data Analysis", "🤖 Model Training", "🔮 Predictions", "📈 Model Comparison", "🎯 Customer Segmentation"],
                default_index=0,
                styles={
                    "container": {"padding": "0!important", "background-color": "#fafafa"},
                    "icon": {"color": "#1f77b4", "font-size": "18px"},
                    "nav-link": {"font-size": "16px", "text-align": "left", "margin": "0px", "--hover-color": "#eee"},
                    "nav-link-selected": {"background-color": "#1f77b4"},
                }
            )
        else:
            # Fallback to selectbox
            selected = st.selectbox(
                "Select Page",
                ["🏠 Dashboard", "📊 Data Analysis", "🤖 Model Training", "🔮 Predictions", "📈 Model Comparison", "🎯 Customer Segmentation"]
            )

    # Load data
    if not st.session_state.data_loaded:
        with st.spinner("Loading and preparing data..."):
            try:
                df, preprocessor, X_train, X_test, y_train, y_test, X_full, y_full = load_and_prepare_data()
                st.session_state.df = df
                st.session_state.preprocessor = preprocessor
                st.session_state.X_train = X_train
                st.session_state.X_test = X_test
                st.session_state.y_train = y_train
                st.session_state.y_test = y_test
                st.session_state.X_full = X_full
                st.session_state.y_full = y_full
                st.session_state.data_loaded = True
            except Exception as e:
                st.error(f"Error loading data: {e}")
                return

    # Get data from session state
    df = st.session_state.df
    preprocessor = st.session_state.preprocessor
    X_train = st.session_state.X_train
    X_test = st.session_state.X_test
    y_train = st.session_state.y_train
    y_test = st.session_state.y_test

    # Initialize visualizer
    visualizer = ChurnVisualizer(df, preprocessor)

    # Page routing
    if selected == "🏠 Dashboard":
        show_dashboard(df, visualizer)
    elif selected == "📊 Data Analysis":
        show_data_analysis(df, visualizer)
    elif selected == "🤖 Model Training":
        show_model_training(X_train, X_test, y_train, y_test, preprocessor)
    elif selected == "🔮 Predictions":
        show_predictions(df, preprocessor)
    elif selected == "📈 Model Comparison":
        show_model_comparison()
    elif selected == "🎯 Customer Segmentation":
        show_customer_segmentation(df, visualizer)

def show_dashboard(df, visualizer):
    """Main dashboard page"""
    st.markdown('<h1 class="main-header">🏠 Customer Churn Dashboard</h1>', unsafe_allow_html=True)
    
    # Summary metrics
    summary = create_dashboard_summary(df)
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Total Customers", summary['Total Customers'])
    with col2:
        st.metric("Churned Customers", summary['Churned Customers'])
    with col3:
        st.metric("Churn Rate", summary['Churn Rate'])
    with col4:
        st.metric("Avg Monthly Charges", summary['Avg Monthly Charges'])
    with col5:
        st.metric("Avg Tenure", summary['Avg Tenure (months)'])
    
    st.markdown("---")
    
    # Key visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 Churn Distribution")
        fig_churn = visualizer.plot_churn_distribution()
        st.plotly_chart(fig_churn, width='stretch')
    
    with col2:
        st.subheader("🔥 Data Quality Report")
        quality_report = get_data_quality_report(df)
        
        for key, value in quality_report.items():
            st.markdown(f"**{key.replace('_', ' ').title()}:** {value}")
    
    # Key insights
    st.subheader("💡 Key Insights")
    insights = [
        f"• {summary['Churn Rate']} of customers have churned",
        f"• Average customer tenure is {summary['Avg Tenure (months)']} months",
        f"• Average monthly charges are {summary['Avg Monthly Charges']}",
        "• Month-to-month contracts show higher churn rates",
        "• Electronic check payment method correlates with higher churn"
    ]
    
    for insight in insights:
        st.markdown(insight)

def show_data_analysis(df, visualizer):
    """Data analysis and exploration page"""
    st.markdown('<h1 class="main-header">📊 Data Analysis & Exploration</h1>', unsafe_allow_html=True)
    
    # Data overview
    st.subheader("📋 Dataset Overview")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Dataset Shape:**")
        st.write(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
        
        st.markdown("**Sample Data:**")
        st.dataframe(df.head(), width='stretch')
    
    with col2:
        st.markdown("**Data Types:**")
        st.dataframe(df.dtypes.value_counts().rename_axis('Data Type').reset_index(name='Count'))
        
        st.markdown("**Missing Values:**")
        missing_data = df.isnull().sum()
        if missing_data.sum() > 0:
            st.dataframe(missing_data[missing_data > 0].reset_index())
        else:
            st.success("No missing values found!")
    
    st.markdown("---")
    
    # Visualizations
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Feature Distributions", "🔗 Correlations", "📊 Categorical Analysis", "📦 Numerical Analysis"])
    
    with tab1:
        st.subheader("Feature Distributions")
        fig_dist = visualizer.plot_feature_distributions()
        st.plotly_chart(fig_dist, width='stretch')
    
    with tab2:
        st.subheader("Feature Correlation Heatmap")
        fig_corr = visualizer.plot_correlation_heatmap()
        st.plotly_chart(fig_corr, width='stretch')
    
    with tab3:
        st.subheader("Churn Rate by Categorical Features")
        fig_cat = visualizer.plot_churn_by_categorical_features()
        st.plotly_chart(fig_cat, width='stretch')
    
    with tab4:
        st.subheader("Numerical Features by Churn Status")
        fig_num = visualizer.plot_numerical_features_by_churn()
        st.plotly_chart(fig_num, width='stretch')

def show_model_training(X_train, X_test, y_train, y_test, preprocessor):
    """Model training and evaluation page"""
    st.markdown('<h1 class="main-header">🤖 Model Training & Evaluation</h1>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🚀 Train Multiple Models")
        
        if st.button("🏃‍♂️ Start Training", type="primary"):
            with st.spinner("Training models... This may take a few minutes."):
                # Train models without caching to preserve feature names
                trainer = ModelTrainer()
                results = trainer.train_basic_models(X_train, y_train, X_test, y_test)
                
                st.session_state.model_results = results
                st.session_state.trainer = trainer
                st.session_state.models_trained = True
                
                # Store feature names for predictions
                st.session_state.feature_names = trainer.feature_names
                
                st.success("✅ Models trained successfully!")
    
    with col2:
        st.subheader("📊 Training Info")
        st.info(f"""
        **Training Set:** {X_train.shape[0]} samples
        **Test Set:** {X_test.shape[0]} samples
        **Features:** {X_train.shape[1]}
        **Models:** Random Forest, XGBoost, Logistic Regression, SVM
        """)
    
    # Show results if models are trained
    if st.session_state.models_trained and 'model_results' in st.session_state:
        st.markdown("---")
        st.subheader("📈 Training Results")
        
        results = st.session_state.model_results
        trainer = st.session_state.trainer
        
        # Model comparison table
        comparison_df = trainer.compare_models(results)
        st.dataframe(comparison_df, width='stretch')
        
        # Visualize model comparison
        visualizer = ChurnVisualizer(st.session_state.df)
        fig_comparison = visualizer.plot_model_performance_comparison(comparison_df)
        st.plotly_chart(fig_comparison, width='stretch')
        
        # Best model selection
        best_model_name, best_model = trainer.select_best_model(results)
        st.success(f"🏆 Best Model: **{best_model_name}**")
        
        # Feature importance for tree-based models
        if hasattr(best_model, 'feature_importances_'):
            feature_importance = trainer.get_feature_importance(best_model, preprocessor.feature_names)
            fig_importance = visualizer.plot_feature_importance(feature_importance)
            if fig_importance:
                st.plotly_chart(fig_importance, width='stretch')

def show_predictions(df, preprocessor):
    """Predictions page with user input"""
    st.markdown('<h1 class="main-header">🔮 Make Predictions</h1>', unsafe_allow_html=True)
    
    if not st.session_state.models_trained or 'model_results' not in st.session_state:
        st.warning("⚠️ Please train models first in the Model Training section.")
        return
    
    st.subheader("📝 Enter Customer Details")
    
    # Get original data for input options
    original_df = df.copy()
    
    # Debug toggle
    debug_mode = st.sidebar.checkbox("🐛 Debug Mode", help="Show detailed processing steps")
    
    # Create input form with better error handling
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        user_input = {}
        
        # Get categorical and numerical columns with error handling
        try:
            categorical_cols = original_df.select_dtypes(include=['object']).columns.tolist()
            if 'customerID' in categorical_cols:
                categorical_cols.remove('customerID')
            if 'Churn' in categorical_cols:
                categorical_cols.remove('Churn')
            
            numerical_cols = original_df.select_dtypes(include=[np.number]).columns.tolist()
            
            # Create inputs with validation
            for i, col in enumerate(categorical_cols + numerical_cols):
                column_container = col1 if i % 3 == 0 else col2 if i % 3 == 1 else col3
                
                with column_container:
                    if col in categorical_cols:
                        try:
                            options = sorted([str(x) for x in original_df[col].dropna().unique().tolist()])
                            if not options:
                                options = ['Unknown']
                            user_input[col] = st.selectbox(f"{col}:", options, key=col)
                        except Exception as e:
                            st.error(f"Error with column {col}: {e}")
                            user_input[col] = "Unknown"
                    else:
                        try:
                            values = original_df[col].dropna()
                            if len(values) == 0:
                                mean_val, min_val, max_val = 0.0, 0.0, 100.0
                            else:
                                mean_val = float(values.mean())
                                min_val = float(values.min())
                                max_val = float(values.max())
                            
                            # Add step parameter for decimal values
                            step = 0.01 if col in ['MonthlyCharges', 'TotalCharges'] else 1.0
                            
                            user_input[col] = st.number_input(
                                f"{col}:",
                                min_value=min_val,
                                max_value=max_val,
                                value=mean_val,
                                key=col,
                                step=step
                            )
                        except Exception as e:
                            st.error(f"Error with numerical column {col}: {e}")
                            user_input[col] = 0.0
        
        except Exception as e:
            st.error(f"Error setting up input form: {e}")
            return
        
        submitted = st.form_submit_button("🔮 Predict Churn", type="primary")
        
        if submitted:
            try:
                with st.spinner("Making prediction..."):
                    # Get the best model
                    results = st.session_state.model_results
                    trainer = st.session_state.trainer
                    best_model_name, best_model = trainer.select_best_model(results)
                    
                    if debug_mode:
                        st.write(f"**Using model:** {best_model_name}")
                        st.write("**User input:**")
                        st.json(user_input)
                    
                    # Prepare input data with error handling
                    try:
                        input_data = preprocessor.prepare_input_data(user_input)
                        if debug_mode:
                            st.write(f"**Processed input shape:** {input_data.shape}")
                            st.write(f"**Processed input columns:** {input_data.columns.tolist()}")
                            st.write(f"**Expected feature names:** {st.session_state.feature_names if 'feature_names' in st.session_state else 'Not stored'}")
                    except Exception as e:
                        st.error(f"❌ Error preparing input data: {e}")
                        if debug_mode:
                            import traceback
                            st.code(traceback.format_exc())
                        return
                    
                    # Make prediction with error handling
                    try:
                        prediction = best_model.predict(input_data)[0]
                        prediction_proba = best_model.predict_proba(input_data)[0]
                        
                        if debug_mode:
                            st.write(f"**Raw prediction:** {prediction}")
                            st.write(f"**Prediction probabilities:** {prediction_proba}")
                            
                    except Exception as e:
                        st.error(f"❌ Error making prediction: {e}")
                        if debug_mode:
                            import traceback
                            st.code(traceback.format_exc())
                        return
                    
                    # Display results
                    st.markdown("---")
                    st.subheader("🎯 Prediction Results")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        if prediction == 1:
                            st.markdown(
                                '<div class="warning-box"><h3>⚠️ HIGH RISK</h3><p>This customer is likely to churn</p></div>',
                                unsafe_allow_html=True
                            )
                        else:
                            st.markdown(
                                '<div class="success-box"><h3>✅ LOW RISK</h3><p>This customer is likely to stay</p></div>',
                                unsafe_allow_html=True
                            )
                    
                    with col2:
                        st.subheader("📊 Prediction Confidence")
                        try:
                            churn_prob = prediction_proba[1] * 100
                            stay_prob = prediction_proba[0] * 100
                            
                            st.metric("Churn Probability", f"{churn_prob:.1f}%")
                            st.metric("Retention Probability", f"{stay_prob:.1f}%")
                        except Exception as e:
                            st.error(f"Error calculating probabilities: {e}")
                    
                    # Recommendations
                    st.subheader("💡 Recommendations")
                    if prediction == 1:
                        recommendations = [
                            "🎯 Offer retention incentives or discounts",
                            "📞 Initiate proactive customer outreach",
                            "📊 Analyze customer usage patterns for personalized offers",
                            "🔄 Consider contract upgrade options",
                            "💬 Schedule customer satisfaction survey"
                        ]
                    else:
                        recommendations = [
                            "✨ Customer appears satisfied - maintain current service level",
                            "📈 Consider upselling opportunities",
                            "🎁 Offer loyalty rewards program",
                            "📝 Collect feedback for continuous improvement"
                        ]
                    
                    for rec in recommendations:
                        st.markdown(rec)
                        
            except Exception as e:
                st.error(f"❌ Unexpected error during prediction: {e}")
                if debug_mode:
                    import traceback
                    st.code(traceback.format_exc())

def show_model_comparison():
    """Detailed model comparison page"""
    st.markdown('<h1 class="main-header">📈 Model Comparison & Analysis</h1>', unsafe_allow_html=True)
    
    if not st.session_state.models_trained or 'model_results' not in st.session_state:
        st.warning("⚠️ Please train models first in the Model Training section.")
        return
    
    results = st.session_state.model_results
    trainer = st.session_state.trainer
    visualizer = ChurnVisualizer(st.session_state.df)
    
    # Model selection for detailed analysis
    model_names = list(results.keys())
    selected_model = st.selectbox("Select a model for detailed analysis:", model_names)
    
    if selected_model:
        model_result = results[selected_model]
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Confusion Matrix
            st.subheader("🎯 Confusion Matrix")
            fig_cm = visualizer.plot_confusion_matrix(
                st.session_state.y_test,
                model_result['predictions'],
                selected_model
            )
            st.plotly_chart(fig_cm, width='stretch')
        
        with col2:
            # ROC Curve
            st.subheader("📈 ROC Curve")
            fig_roc = visualizer.plot_roc_curve(
                st.session_state.y_test,
                model_result['probabilities'],
                selected_model
            )
            st.plotly_chart(fig_roc, width='stretch')
        
        # Precision-Recall Curve
        st.subheader("📊 Precision-Recall Curve")
        fig_pr = visualizer.plot_precision_recall_curve(
            st.session_state.y_test,
            model_result['probabilities'],
            selected_model
        )
        st.plotly_chart(fig_pr, width='stretch')
        
        # Detailed metrics
        st.subheader("📋 Detailed Metrics")
        metrics = model_result['metrics']
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
        with col2:
            st.metric("Precision", f"{metrics['precision']:.4f}")
        with col3:
            st.metric("Recall", f"{metrics['recall']:.4f}")
        with col4:
            st.metric("F1 Score", f"{metrics['f1']:.4f}")

def show_customer_segmentation(df, visualizer):
    """Customer segmentation analysis page"""
    st.markdown('<h1 class="main-header">🎯 Customer Segmentation</h1>', unsafe_allow_html=True)
    
    st.subheader("📊 Segmentation Analysis")
    
    # Create segmentation
    fig_segment, segment_data = visualizer.create_customer_segmentation()
    st.plotly_chart(fig_segment, width='stretch')
    
    # Segment details
    st.subheader("📋 Segment Details")
    st.dataframe(segment_data, width='stretch')
    
    # Insights
    st.subheader("💡 Segmentation Insights")
    
    insights = []
    high_churn_segments = segment_data[segment_data['ChurnRate'] > 0.3]
    low_churn_segments = segment_data[segment_data['ChurnRate'] < 0.1]
    
    if not high_churn_segments.empty:
        insights.append("🚨 **High Risk Segments:**")
        for _, row in high_churn_segments.iterrows():
            insights.append(f"   • {row['TenureSegment']} customers with {row['ChargesSegment']} charges: {row['ChurnRate']:.1%} churn rate")
    
    if not low_churn_segments.empty:
        insights.append("✅ **Low Risk Segments:**")
        for _, row in low_churn_segments.iterrows():
            insights.append(f"   • {row['TenureSegment']} customers with {row['ChargesSegment']} charges: {row['ChurnRate']:.1%} churn rate")
    
    for insight in insights:
        st.markdown(insight)

if __name__ == "__main__":
    main()
