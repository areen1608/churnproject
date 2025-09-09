"""
Enhanced machine learning models with multiple algorithms and hyperparameter tuning
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    SMOTE_AVAILABLE = False

import joblib
import streamlit as st
try:
    from loguru import logger
except ImportError:
    import logging
    logger = logging.getLogger(__name__)

from config import MODEL_CONFIG, PREPROCESSING_CONFIG, MODELS_PATH

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.model_results = {}
        
    def initialize_models(self):
        """Initialize different ML models"""
        self.models = {
            'Random Forest': RandomForestClassifier(
                random_state=PREPROCESSING_CONFIG['random_state']
            ),
            'Logistic Regression': LogisticRegression(
                random_state=PREPROCESSING_CONFIG['random_state'],
                max_iter=1000
            ),
            'SVM': SVC(
                random_state=PREPROCESSING_CONFIG['random_state'],
                probability=True
            )
        }
        
        if XGBOOST_AVAILABLE:
            self.models['XGBoost'] = XGBClassifier(
                random_state=PREPROCESSING_CONFIG['random_state'],
                eval_metric='logloss'
            )
        
    def handle_class_imbalance(self, X_train, y_train):
        """Handle class imbalance using SMOTE"""
        if SMOTE_AVAILABLE:
            smote = SMOTE(random_state=PREPROCESSING_CONFIG['random_state'])
            X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
            logger.info(f"SMOTE applied. Original shape: {X_train.shape}, Resampled shape: {X_resampled.shape}")
            return X_resampled, y_resampled
        else:
            logger.warning("SMOTE not available. Using original data.")
            return X_train, y_train
    
    def train_basic_models(self, X_train, y_train, X_test, y_test):
        """Train basic models without hyperparameter tuning"""
        self.initialize_models()
        
        # Store feature names for later use
        self.feature_names = X_train.columns.tolist()
        
        # Handle class imbalance
        X_train_balanced, y_train_balanced = self.handle_class_imbalance(X_train, y_train)
        
        results = {}
        
        for name, model in self.models.items():
            logger.info(f"Training {name}...")
            
            try:
                # Train model
                model.fit(X_train_balanced, y_train_balanced)
                
                # Make predictions
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                
                # Calculate metrics
                metrics = self.calculate_metrics(y_test, y_pred, y_pred_proba)
                
                # Cross-validation score
                cv_scores = cross_val_score(
                    model, X_train_balanced, y_train_balanced, 
                    cv=PREPROCESSING_CONFIG['cv_folds'], 
                    scoring='accuracy'
                )
                metrics['cv_mean'] = cv_scores.mean()
                metrics['cv_std'] = cv_scores.std()
                
                results[name] = {
                    'model': model,
                    'metrics': metrics,
                    'predictions': y_pred,
                    'probabilities': y_pred_proba
                }
                
                logger.info(f"{name} - Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")
                
            except Exception as e:
                logger.error(f"Error training {name}: {e}")
                continue
        
        self.model_results = results
        return results
    
    def hyperparameter_tuning(self, X_train, y_train, model_name='Random Forest'):
        """Perform hyperparameter tuning for specified model"""
        logger.info(f"Starting hyperparameter tuning for {model_name}...")
        
        # Handle class imbalance
        X_train_balanced, y_train_balanced = self.handle_class_imbalance(X_train, y_train)
        
        if model_name == 'Random Forest':
            model = RandomForestClassifier(random_state=PREPROCESSING_CONFIG['random_state'])
            param_grid = MODEL_CONFIG['random_forest']
        elif model_name == 'XGBoost' and XGBOOST_AVAILABLE:
            model = XGBClassifier(random_state=PREPROCESSING_CONFIG['random_state'], eval_metric='logloss')
            param_grid = MODEL_CONFIG['xgboost']
        elif model_name == 'Logistic Regression':
            model = LogisticRegression(random_state=PREPROCESSING_CONFIG['random_state'], max_iter=1000)
            param_grid = MODEL_CONFIG['logistic_regression']
        else:
            raise ValueError(f"Hyperparameter tuning not supported for {model_name}")
        
        # Perform grid search
        grid_search = GridSearchCV(
            model, param_grid, 
            cv=PREPROCESSING_CONFIG['cv_folds'], 
            scoring='f1', 
            n_jobs=-1
        )
        
        grid_search.fit(X_train_balanced, y_train_balanced)
        
        logger.info(f"Best parameters for {model_name}: {grid_search.best_params_}")
        logger.info(f"Best cross-validation score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_, grid_search.best_params_
    
    def calculate_metrics(self, y_true, y_pred, y_pred_proba=None):
        """Calculate comprehensive evaluation metrics"""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted'),
            'recall': recall_score(y_true, y_pred, average='weighted'),
            'f1': f1_score(y_true, y_pred, average='weighted')
        }
        
        if y_pred_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
        
        return metrics
    
    def compare_models(self, results):
        """Compare model performances"""
        comparison_df = pd.DataFrame()
        
        for name, result in results.items():
            metrics = result['metrics']
            row = pd.DataFrame([metrics])
            row['Model'] = name
            comparison_df = pd.concat([comparison_df, row], ignore_index=True)
        
        # Set Model as first column
        cols = ['Model'] + [col for col in comparison_df.columns if col != 'Model']
        comparison_df = comparison_df[cols]
        
        # Sort by F1 score
        comparison_df = comparison_df.sort_values('f1', ascending=False)
        
        return comparison_df
    
    def select_best_model(self, results, metric='f1'):
        """Select best model based on specified metric"""
        best_score = -1
        best_model_name = None
        
        for name, result in results.items():
            score = result['metrics'][metric]
            if score > best_score:
                best_score = score
                best_model_name = name
        
        self.best_model = results[best_model_name]['model']
        logger.info(f"Best model selected: {best_model_name} ({metric}: {best_score:.4f})")
        
        return best_model_name, self.best_model
    
    def save_model(self, model, model_name):
        """Save trained model to disk"""
        model_path = MODELS_PATH / f"{model_name.lower().replace(' ', '_')}_model.joblib"
        joblib.dump(model, model_path)
        logger.info(f"Model saved to {model_path}")
        return model_path
    
    def load_model(self, model_path):
        """Load trained model from disk"""
        model = joblib.load(model_path)
        logger.info(f"Model loaded from {model_path}")
        return model
    
    def get_feature_importance(self, model, feature_names):
        """Get feature importance from trained model"""
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            feature_importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            return feature_importance_df
        else:
            return None

# Cached training function removed - using direct training for better feature name handling
