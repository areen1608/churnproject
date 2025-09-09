"""
Model explainability and interpretability module using SHAP
"""

import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st
from loguru import logger

class ModelExplainer:
    def __init__(self, model, X_train, feature_names):
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names
        self.explainer = None
        self.shap_values = None
        
    def initialize_explainer(self, explainer_type='auto'):
        """Initialize SHAP explainer based on model type"""
        try:
            if explainer_type == 'auto':
                # Auto-detect best explainer type
                if hasattr(self.model, 'decision_function'):
                    self.explainer = shap.LinearExplainer(self.model, self.X_train)
                elif hasattr(self.model, 'predict_proba'):
                    if 'RandomForest' in str(type(self.model)) or 'XGB' in str(type(self.model)):
                        self.explainer = shap.TreeExplainer(self.model)
                    else:
                        # Use KernelExplainer for other models (slower but universal)
                        background = shap.sample(self.X_train, 100)  # Sample for efficiency
                        self.explainer = shap.KernelExplainer(self.model.predict_proba, background)
                else:
                    # Fallback to KernelExplainer
                    background = shap.sample(self.X_train, 100)
                    self.explainer = shap.KernelExplainer(self.model.predict, background)
            
            logger.info(f"SHAP explainer initialized: {type(self.explainer).__name__}")
            return True
            
        except Exception as e:
            logger.error(f"Error initializing SHAP explainer: {e}")
            return False
    
    def calculate_shap_values(self, X_explain, max_samples=100):
        """Calculate SHAP values for given dataset"""
        if self.explainer is None:
            if not self.initialize_explainer():
                return None
        
        try:
            # Limit samples for performance
            X_sample = X_explain.head(max_samples) if len(X_explain) > max_samples else X_explain
            
            if isinstance(self.explainer, shap.TreeExplainer):
                self.shap_values = self.explainer.shap_values(X_sample)
                # For binary classification, take positive class values
                if isinstance(self.shap_values, list):
                    self.shap_values = self.shap_values[1]
            else:
                self.shap_values = self.explainer.shap_values(X_sample)
                if len(self.shap_values.shape) == 3:  # Multi-class output
                    self.shap_values = self.shap_values[:, :, 1]  # Take positive class
            
            logger.info(f"SHAP values calculated for {X_sample.shape[0]} samples")
            return self.shap_values
            
        except Exception as e:
            logger.error(f"Error calculating SHAP values: {e}")
            return None
    
    def plot_summary_plot(self, X_explain, max_samples=100):
        """Create SHAP summary plot"""
        if self.shap_values is None:
            self.calculate_shap_values(X_explain, max_samples)
        
        if self.shap_values is None:
            return None
            
        try:
            # Create matplotlib figure
            plt.figure(figsize=(10, 8))
            X_sample = X_explain.head(max_samples) if len(X_explain) > max_samples else X_explain
            shap.summary_plot(self.shap_values, X_sample, feature_names=self.feature_names, show=False)
            plt.tight_layout()
            return plt.gcf()
            
        except Exception as e:
            logger.error(f"Error creating SHAP summary plot: {e}")
            return None
    
    def plot_feature_importance(self, X_explain, max_samples=100):
        """Create feature importance plot based on SHAP values"""
        if self.shap_values is None:
            self.calculate_shap_values(X_explain, max_samples)
            
        if self.shap_values is None:
            return None
            
        try:
            # Calculate mean absolute SHAP values for each feature
            feature_importance = np.abs(self.shap_values).mean(axis=0)
            
            # Create DataFrame for plotting
            importance_df = pd.DataFrame({
                'feature': self.feature_names,
                'importance': feature_importance
            }).sort_values('importance', ascending=True)
            
            # Take top 15 features
            top_features = importance_df.tail(15)
            
            # Create plotly bar chart
            fig = px.bar(
                top_features,
                x='importance',
                y='feature',
                orientation='h',
                title='Top 15 Features by SHAP Importance',
                labels={'importance': 'Mean |SHAP Value|', 'feature': 'Features'},
                color='importance',
                color_continuous_scale='viridis'
            )
            
            fig.update_layout(height=600, showlegend=False)
            return fig
            
        except Exception as e:
            logger.error(f"Error creating feature importance plot: {e}")
            return None
    
    def plot_waterfall_plot(self, X_explain, instance_idx=0):
        """Create waterfall plot for individual prediction explanation"""
        if self.shap_values is None:
            self.calculate_shap_values(X_explain)
            
        if self.shap_values is None:
            return None
            
        try:
            # Create matplotlib figure
            plt.figure(figsize=(10, 8))
            X_sample = X_explain.head(len(self.shap_values))
            
            shap.plots.waterfall(
                shap.Explanation(
                    values=self.shap_values[instance_idx],
                    base_values=self.explainer.expected_value if hasattr(self.explainer, 'expected_value') else 0,
                    data=X_sample.iloc[instance_idx].values,
                    feature_names=self.feature_names
                ),
                show=False
            )
            plt.tight_layout()
            return plt.gcf()
            
        except Exception as e:
            logger.error(f"Error creating waterfall plot: {e}")
            return None
    
    def explain_single_prediction(self, instance_data):
        """Explain a single prediction instance"""
        if self.explainer is None:
            if not self.initialize_explainer():
                return None
        
        try:
            # Calculate SHAP values for single instance
            if isinstance(self.explainer, shap.TreeExplainer):
                shap_vals = self.explainer.shap_values(instance_data)
                if isinstance(shap_vals, list):
                    shap_vals = shap_vals[1]  # Take positive class
            else:
                shap_vals = self.explainer.shap_values(instance_data)
                if len(shap_vals.shape) == 3:
                    shap_vals = shap_vals[:, :, 1]
            
            # Create explanation DataFrame
            explanation_df = pd.DataFrame({
                'feature': self.feature_names,
                'feature_value': instance_data.values[0],
                'shap_value': shap_vals[0],
                'abs_shap_value': np.abs(shap_vals[0])
            }).sort_values('abs_shap_value', ascending=False)
            
            return explanation_df
            
        except Exception as e:
            logger.error(f"Error explaining single prediction: {e}")
            return None
    
    def plot_single_prediction_explanation(self, explanation_df, top_n=10):
        """Plot explanation for single prediction"""
        if explanation_df is None:
            return None
            
        try:
            # Take top N features by absolute SHAP value
            top_features = explanation_df.head(top_n)
            
            # Create color map (positive = red, negative = blue)
            colors = ['red' if x > 0 else 'blue' for x in top_features['shap_value']]
            
            fig = go.Figure()
            
            fig.add_trace(go.Bar(
                y=top_features['feature'],
                x=top_features['shap_value'],
                orientation='h',
                marker_color=colors,
                text=[f'{val:.3f}' for val in top_features['shap_value']],
                textposition='outside'
            ))
            
            fig.update_layout(
                title=f'Top {top_n} Feature Contributions to Prediction',
                xaxis_title='SHAP Value (Impact on Prediction)',
                yaxis_title='Features',
                height=500,
                yaxis={'categoryorder': 'total ascending'}
            )
            
            # Add vertical line at x=0
            fig.add_vline(x=0, line_dash="dash", line_color="gray")
            
            return fig
            
        except Exception as e:
            logger.error(f"Error plotting single prediction explanation: {e}")
            return None
    
    def get_global_feature_importance(self, X_explain, max_samples=100):
        """Get global feature importance across all samples"""
        if self.shap_values is None:
            self.calculate_shap_values(X_explain, max_samples)
            
        if self.shap_values is None:
            return None
            
        try:
            # Calculate various importance metrics
            importance_stats = pd.DataFrame({
                'feature': self.feature_names,
                'mean_abs_shap': np.abs(self.shap_values).mean(axis=0),
                'mean_shap': self.shap_values.mean(axis=0),
                'std_shap': self.shap_values.std(axis=0),
                'max_abs_shap': np.abs(self.shap_values).max(axis=0)
            }).sort_values('mean_abs_shap', ascending=False)
            
            return importance_stats
            
        except Exception as e:
            logger.error(f"Error calculating global feature importance: {e}")
            return None
    
    def plot_dependence_plot(self, feature_name, X_explain, max_samples=100):
        """Create SHAP dependence plot for a specific feature"""
        if self.shap_values is None:
            self.calculate_shap_values(X_explain, max_samples)
            
        if self.shap_values is None or feature_name not in self.feature_names:
            return None
            
        try:
            feature_idx = self.feature_names.index(feature_name)
            X_sample = X_explain.head(max_samples) if len(X_explain) > max_samples else X_explain
            
            plt.figure(figsize=(10, 6))
            shap.dependence_plot(
                feature_idx, 
                self.shap_values, 
                X_sample, 
                feature_names=self.feature_names,
                show=False
            )
            plt.tight_layout()
            return plt.gcf()
            
        except Exception as e:
            logger.error(f"Error creating dependence plot: {e}")
            return None

def create_model_explanation_summary(explainer, X_explain, instance_data=None):
    """Create a comprehensive model explanation summary"""
    summary = {}
    
    # Global importance
    global_importance = explainer.get_global_feature_importance(X_explain)
    if global_importance is not None:
        summary['top_global_features'] = global_importance.head(10)['feature'].tolist()
        summary['global_importance_stats'] = global_importance.head(10)
    
    # Single instance explanation if provided
    if instance_data is not None:
        single_explanation = explainer.explain_single_prediction(instance_data)
        if single_explanation is not None:
            summary['top_instance_features'] = single_explanation.head(10)['feature'].tolist()
            summary['instance_explanation'] = single_explanation.head(10)
    
    return summary
