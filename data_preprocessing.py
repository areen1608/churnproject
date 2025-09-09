"""
Enhanced data preprocessing and feature engineering module
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import streamlit as st
from loguru import logger
from config import DATA_PATH, PREPROCESSING_CONFIG, FEATURE_ENGINEERING

class DataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.feature_names = []
        
    @st.cache_data
    def load_data(_self):
        """Load and perform initial data cleaning"""
        try:
            df = pd.read_csv(DATA_PATH)
            logger.info(f"Data loaded successfully. Shape: {df.shape}")
            
            # Handle missing values in TotalCharges
            df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
            
            # Fill missing TotalCharges with median based on tenure
            df['TotalCharges'] = df.groupby('tenure')['TotalCharges'].transform(
                lambda x: x.fillna(x.median())
            )
            
            # If still missing, fill with overall median
            df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
            
            logger.info(f"Data cleaning completed. Final shape: {df.shape}")
            return df
            
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def create_features(self, df):
        """Create additional features from existing data"""
        df_features = df.copy()
        
        if FEATURE_ENGINEERING['create_ratio_features']:
            # Create ratio features
            df_features['MonthlyCharges_to_tenure'] = df_features['MonthlyCharges'] / (df_features['tenure'] + 1)
            df_features['TotalCharges_to_tenure'] = df_features['TotalCharges'] / (df_features['tenure'] + 1)
            df_features['AvgCharges_per_month'] = df_features['TotalCharges'] / (df_features['tenure'] + 1)
        
        if FEATURE_ENGINEERING['create_binned_features']:
            # Create binned features with numeric labels
            df_features['tenure_group'] = pd.cut(df_features['tenure'], 
                                               bins=[0, 12, 24, 48, 72], 
                                               labels=[0, 1, 2, 3])
            
            df_features['MonthlyCharges_group'] = pd.cut(df_features['MonthlyCharges'], 
                                                       bins=[0, 35, 65, 95, 120], 
                                                       labels=[0, 1, 2, 3])
        
        if FEATURE_ENGINEERING['create_interaction_features']:
            # Create interaction features
            df_features['Contract_PaymentMethod'] = df_features['Contract'] + '_' + df_features['PaymentMethod']
            df_features['InternetService_StreamingTV'] = df_features['InternetService'] + '_' + df_features['StreamingTV']
        
        return df_features
    
    def encode_categorical_features(self, df, is_training=True):
        """Encode categorical features"""
        df_encoded = df.copy()
        
        # Get categorical columns (including 'category' dtype from pd.cut)
        categorical_columns = df_encoded.select_dtypes(include=['object', 'category']).columns.tolist()
        if 'customerID' in categorical_columns:
            categorical_columns.remove('customerID')
        if 'Churn' in categorical_columns:
            categorical_columns.remove('Churn')
        
        # Convert category columns to numeric if they are from pd.cut with numeric labels
        for column in categorical_columns.copy():
            if df_encoded[column].dtype.name == 'category':
                # Check if categories are numeric
                try:
                    numeric_categories = pd.to_numeric(df_encoded[column].cat.categories)
                    # Convert to numeric
                    df_encoded[column] = df_encoded[column].cat.codes
                    categorical_columns.remove(column)  # Remove from categorical list
                except (ValueError, TypeError):
                    # Keep as categorical if not numeric
                    df_encoded[column] = df_encoded[column].astype(str)
        
        for column in categorical_columns:
            if is_training:
                le = LabelEncoder()
                df_encoded[column] = le.fit_transform(df_encoded[column].astype(str))
                self.label_encoders[column] = le
            else:
                if column in self.label_encoders:
                    # Handle unseen categories
                    le = self.label_encoders[column]
                    unique_values = df_encoded[column].astype(str).unique()
                    for value in unique_values:
                        if value not in le.classes_:
                            # Add unseen category to encoder
                            le.classes_ = np.append(le.classes_, value)
                    df_encoded[column] = le.transform(df_encoded[column].astype(str))
        
        # Encode target variable if present
        if 'Churn' in df_encoded.columns and is_training:
            le_target = LabelEncoder()
            df_encoded['Churn'] = le_target.fit_transform(df_encoded['Churn'])
            self.label_encoders['Churn'] = le_target
        
        return df_encoded
    
    def scale_features(self, X, is_training=True):
        """Scale numerical features"""
        if is_training:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        return pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    
    def prepare_data(self, df):
        """Complete data preparation pipeline"""
        # Create additional features
        df_features = self.create_features(df)
        
        # Encode categorical features
        df_encoded = self.encode_categorical_features(df_features, is_training=True)
        
        # Separate features and target
        if 'customerID' in df_encoded.columns:
            df_encoded = df_encoded.drop('customerID', axis=1)
        
        X = df_encoded.drop('Churn', axis=1)
        y = df_encoded['Churn']
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        # Scale features
        X_scaled = self.scale_features(X, is_training=True)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, 
            test_size=PREPROCESSING_CONFIG['test_size'],
            random_state=PREPROCESSING_CONFIG['random_state'],
            stratify=y
        )
        
        logger.info(f"Data preparation completed. Training set: {X_train.shape}, Test set: {X_test.shape}")
        
        return X_train, X_test, y_train, y_test, X_scaled, y
    
    def prepare_input_data(self, user_input):
        """Prepare user input for prediction"""
        # Create DataFrame from user input
        input_df = pd.DataFrame([user_input])
        
        # Apply same feature engineering
        input_features = self.create_features(input_df)
        
        # Encode categorical features
        input_encoded = self.encode_categorical_features(input_features, is_training=False)
        
        # Remove customerID if present
        if 'customerID' in input_encoded.columns:
            input_encoded = input_encoded.drop('customerID', axis=1)
        
        # Ensure all features are present and in correct order
        for feature in self.feature_names:
            if feature not in input_encoded.columns:
                input_encoded[feature] = 0
        
        input_encoded = input_encoded[self.feature_names]
        
        # Scale features
        input_scaled = self.scale_features(input_encoded, is_training=False)
        
        return input_scaled

def get_data_quality_report(df):
    """Generate data quality report"""
    quality_report = {
        'total_rows': len(df),
        'total_columns': len(df.columns),
        'missing_values': df.isnull().sum().sum(),
        'duplicate_rows': df.duplicated().sum(),
        'numerical_columns': len(df.select_dtypes(include=[np.number]).columns),
        'categorical_columns': len(df.select_dtypes(include=['object']).columns)
    }
    
    return quality_report
