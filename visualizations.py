"""
Comprehensive data visualization dashboard with interactive charts
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve
from config import VIZ_CONFIG

class ChurnVisualizer:
    def __init__(self, df, preprocessor=None):
        self.df = df
        self.preprocessor = preprocessor
        
    def plot_churn_distribution(self):
        """Plot churn distribution"""
        fig = px.pie(
            values=self.df['Churn'].value_counts().values,
            names=['No Churn', 'Churn'],
            title='Customer Churn Distribution',
            color_discrete_sequence=['#2E86C1', '#E74C3C']
        )
        fig.update_traces(textposition='inside', textinfo='percent+label')
        return fig
    
    def plot_feature_distributions(self, features=None):
        """Plot distributions of selected features"""
        if features is None:
            # Select top numerical features
            numerical_cols = self.df.select_dtypes(include=[np.number]).columns
            features = numerical_cols[:6].tolist()  # Top 6 features
        
        n_features = len(features)
        cols = 3
        rows = (n_features + cols - 1) // cols
        
        fig = make_subplots(
            rows=rows, cols=cols,
            subplot_titles=features,
            vertical_spacing=0.08
        )
        
        for i, feature in enumerate(features):
            row = i // cols + 1
            col = i % cols + 1
            
            # Create histogram
            hist_data = self.df[feature].dropna()
            fig.add_trace(
                go.Histogram(x=hist_data, name=feature, showlegend=False),
                row=row, col=col
            )
        
        fig.update_layout(
            title_text="Feature Distributions",
            height=300 * rows,
            showlegend=False
        )
        
        return fig
    
    def plot_correlation_heatmap(self):
        """Plot correlation heatmap of numerical features"""
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        correlation_matrix = self.df[numerical_cols].corr()
        
        fig = px.imshow(
            correlation_matrix,
            text_auto=True,
            aspect="auto",
            title="Feature Correlation Heatmap",
            color_continuous_scale='RdBu'
        )
        
        fig.update_layout(
            width=800,
            height=600
        )
        
        return fig
    
    def plot_churn_by_categorical_features(self, max_features=6):
        """Plot churn rates by categorical features"""
        categorical_cols = self.df.select_dtypes(include=['object']).columns.tolist()
        if 'customerID' in categorical_cols:
            categorical_cols.remove('customerID')
        if 'Churn' in categorical_cols:
            categorical_cols.remove('Churn')
        
        # Limit to max_features
        categorical_cols = categorical_cols[:max_features]
        
        n_features = len(categorical_cols)
        cols = 2
        rows = (n_features + cols - 1) // cols
        
        fig = make_subplots(
            rows=rows, cols=cols,
            subplot_titles=categorical_cols,
            vertical_spacing=0.12
        )
        
        for i, feature in enumerate(categorical_cols):
            row = i // cols + 1
            col = i % cols + 1
            
            # Calculate churn rate by feature
            churn_by_feature = self.df.groupby(feature)['Churn'].apply(
                lambda x: (x == 'Yes').sum() / len(x)
            ).reset_index()
            churn_by_feature.columns = [feature, 'Churn_Rate']
            
            fig.add_trace(
                go.Bar(
                    x=churn_by_feature[feature],
                    y=churn_by_feature['Churn_Rate'],
                    name=feature,
                    showlegend=False
                ),
                row=row, col=col
            )
        
        fig.update_layout(
            title_text="Churn Rate by Categorical Features",
            height=400 * rows
        )
        
        return fig
    
    def plot_numerical_features_by_churn(self, max_features=6):
        """Plot numerical features distribution by churn status"""
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        numerical_cols = numerical_cols[:max_features]
        
        n_features = len(numerical_cols)
        cols = 2
        rows = (n_features + cols - 1) // cols
        
        fig = make_subplots(
            rows=rows, cols=cols,
            subplot_titles=numerical_cols,
            vertical_spacing=0.12
        )
        
        for i, feature in enumerate(numerical_cols):
            row = i // cols + 1
            col = i % cols + 1
            
            # Create box plots for each churn status
            churn_yes = self.df[self.df['Churn'] == 'Yes'][feature].dropna()
            churn_no = self.df[self.df['Churn'] == 'No'][feature].dropna()
            
            fig.add_trace(
                go.Box(y=churn_no, name='No Churn', showlegend=(i==0)),
                row=row, col=col
            )
            fig.add_trace(
                go.Box(y=churn_yes, name='Churn', showlegend=(i==0)),
                row=row, col=col
            )
        
        fig.update_layout(
            title_text="Numerical Features Distribution by Churn Status",
            height=400 * rows
        )
        
        return fig
    
    def plot_feature_importance(self, importance_df):
        """Plot feature importance from model"""
        if importance_df is None:
            return None
            
        # Take top 15 features
        top_features = importance_df.head(15)
        
        fig = px.bar(
            top_features,
            x='importance',
            y='feature',
            orientation='h',
            title='Top 15 Feature Importances',
            color='importance',
            color_continuous_scale='viridis'
        )
        
        fig.update_layout(
            yaxis={'categoryorder': 'total ascending'},
            height=600
        )
        
        return fig
    
    def plot_model_performance_comparison(self, comparison_df):
        """Plot model performance comparison"""
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        
        fig = go.Figure()
        
        for metric in metrics:
            if metric in comparison_df.columns:
                fig.add_trace(go.Bar(
                    x=comparison_df['Model'],
                    y=comparison_df[metric],
                    name=metric.upper(),
                    text=[f'{val:.3f}' for val in comparison_df[metric]],
                    textposition='outside'
                ))
        
        fig.update_layout(
            title='Model Performance Comparison',
            xaxis_title='Models',
            yaxis_title='Score',
            barmode='group',
            height=500
        )
        
        return fig
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        
        fig = px.imshow(
            cm,
            text_auto=True,
            aspect="auto",
            title=f"Confusion Matrix - {model_name}",
            labels=dict(x="Predicted", y="Actual"),
            x=['No Churn', 'Churn'],
            y=['No Churn', 'Churn'],
            color_continuous_scale='Blues'
        )
        
        return fig
    
    def plot_roc_curve(self, y_true, y_pred_proba, model_name):
        """Plot ROC curve"""
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode='lines',
            name=f'{model_name} (AUC = {np.trapz(tpr, fpr):.3f})',
            line=dict(width=2)
        ))
        
        # Add diagonal line
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Random Classifier',
            line=dict(dash='dash', color='gray')
        ))
        
        fig.update_layout(
            title=f'ROC Curve - {model_name}',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            width=600,
            height=500
        )
        
        return fig
    
    def plot_precision_recall_curve(self, y_true, y_pred_proba, model_name):
        """Plot precision-recall curve"""
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=recall, y=precision,
            mode='lines',
            name=f'{model_name}',
            line=dict(width=2)
        ))
        
        fig.update_layout(
            title=f'Precision-Recall Curve - {model_name}',
            xaxis_title='Recall',
            yaxis_title='Precision',
            width=600,
            height=500
        )
        
        return fig
    
    def create_customer_segmentation(self):
        """Create customer segmentation analysis"""
        # Create segments based on tenure and charges
        df_segment = self.df.copy()
        
        # Tenure segments
        df_segment['TenureSegment'] = pd.cut(
            df_segment['tenure'],
            bins=[0, 12, 36, 72],
            labels=['New', 'Regular', 'Loyal']
        )
        
        # Monthly charges segments
        df_segment['ChargesSegment'] = pd.cut(
            df_segment['MonthlyCharges'],
            bins=[0, 50, 80, 120],
            labels=['Low', 'Medium', 'High']
        )
        
        # Create segment summary
        segment_analysis = df_segment.groupby(['TenureSegment', 'ChargesSegment']).agg({
            'customerID': 'count',
            'Churn': lambda x: (x == 'Yes').sum() / len(x)
        }).reset_index()
        segment_analysis.columns = ['TenureSegment', 'ChargesSegment', 'CustomerCount', 'ChurnRate']
        
        # Create heatmap
        pivot_table = segment_analysis.pivot(
            index='TenureSegment',
            columns='ChargesSegment',
            values='ChurnRate'
        )
        
        fig = px.imshow(
            pivot_table,
            text_auto='.2f',
            aspect="auto",
            title="Customer Segmentation: Churn Rate by Tenure and Charges",
            color_continuous_scale='RdYlBu_r'
        )
        
        return fig, segment_analysis

def create_dashboard_summary(df):
    """Create summary statistics for dashboard"""
    total_customers = len(df)
    churn_customers = (df['Churn'] == 'Yes').sum()
    churn_rate = churn_customers / total_customers
    
    avg_monthly_charges = df['MonthlyCharges'].mean()
    avg_tenure = df['tenure'].mean()
    
    summary = {
        'Total Customers': total_customers,
        'Churned Customers': churn_customers,
        'Churn Rate': f"{churn_rate:.1%}",
        'Avg Monthly Charges': f"${avg_monthly_charges:.2f}",
        'Avg Tenure (months)': f"{avg_tenure:.1f}"
    }
    
    return summary
