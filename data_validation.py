"""
Data validation and quality assurance module
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
import warnings
from loguru import logger

class DataValidator:
    def __init__(self):
        self.validation_results = {}
        self.quality_issues = []
        
    def validate_schema(self, df: pd.DataFrame, expected_schema: Dict[str, str]) -> bool:
        """Validate DataFrame schema against expected schema"""
        schema_valid = True
        issues = []
        
        # Check if all expected columns are present
        missing_columns = set(expected_schema.keys()) - set(df.columns)
        if missing_columns:
            issues.append(f"Missing columns: {missing_columns}")
            schema_valid = False
        
        # Check data types
        for column, expected_type in expected_schema.items():
            if column in df.columns:
                actual_type = str(df[column].dtype)
                if expected_type == 'numeric' and not pd.api.types.is_numeric_dtype(df[column]):
                    issues.append(f"Column '{column}' should be numeric but is {actual_type}")
                    schema_valid = False
                elif expected_type == 'categorical' and not (df[column].dtype == 'object' or df[column].dtype.name == 'category'):
                    issues.append(f"Column '{column}' should be categorical but is {actual_type}")
                    schema_valid = False
        
        self.validation_results['schema'] = {
            'valid': schema_valid,
            'issues': issues
        }
        
        if not schema_valid:
            self.quality_issues.extend(issues)
        
        logger.info(f"Schema validation: {'PASSED' if schema_valid else 'FAILED'}")
        return schema_valid
    
    def validate_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Comprehensive data quality validation"""
        quality_report = {
            'total_rows': len(df),
            'total_columns': len(df.columns),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024 / 1024,
            'issues': []
        }
        
        # Missing values check
        missing_data = df.isnull().sum()
        total_missing = missing_data.sum()
        if total_missing > 0:
            missing_percentage = (total_missing / (len(df) * len(df.columns))) * 100
            quality_report['missing_values'] = {
                'total_missing': total_missing,
                'percentage': round(missing_percentage, 2),
                'columns_affected': missing_data[missing_data > 0].to_dict()
            }
            
            if missing_percentage > 5:
                issue = f"High percentage of missing values: {missing_percentage:.2f}%"
                quality_report['issues'].append(issue)
                self.quality_issues.append(issue)
        
        # Duplicate rows check
        duplicate_count = df.duplicated().sum()
        if duplicate_count > 0:
            duplicate_percentage = (duplicate_count / len(df)) * 100
            quality_report['duplicates'] = {
                'count': duplicate_count,
                'percentage': round(duplicate_percentage, 2)
            }
            
            if duplicate_percentage > 1:
                issue = f"High percentage of duplicate rows: {duplicate_percentage:.2f}%"
                quality_report['issues'].append(issue)
                self.quality_issues.append(issue)
        
        # Data type consistency
        mixed_types = self._check_mixed_types(df)
        if mixed_types:
            quality_report['mixed_types'] = mixed_types
            quality_report['issues'].extend([f"Mixed data types in column: {col}" for col in mixed_types])
            self.quality_issues.extend([f"Mixed data types in column: {col}" for col in mixed_types])
        
        # Outlier detection for numerical columns
        numerical_columns = df.select_dtypes(include=[np.number]).columns
        outliers_info = self._detect_outliers(df[numerical_columns])
        if outliers_info:
            quality_report['outliers'] = outliers_info
        
        # Cardinality check
        cardinality_info = self._check_cardinality(df)
        quality_report['cardinality'] = cardinality_info
        
        # Value range validation for specific columns
        range_issues = self._validate_value_ranges(df)
        if range_issues:
            quality_report['range_issues'] = range_issues
            quality_report['issues'].extend(range_issues)
            self.quality_issues.extend(range_issues)
        
        self.validation_results['quality'] = quality_report
        logger.info(f"Data quality validation completed. Issues found: {len(quality_report['issues'])}")
        
        return quality_report
    
    def _check_mixed_types(self, df: pd.DataFrame) -> List[str]:
        """Check for columns with mixed data types"""
        mixed_type_columns = []
        
        for column in df.columns:
            if df[column].dtype == 'object':
                # Check if column contains mixed numeric and string values
                non_null_values = df[column].dropna()
                if len(non_null_values) > 0:
                    numeric_count = 0
                    string_count = 0
                    
                    for value in non_null_values.head(1000):  # Sample first 1000 for performance
                        try:
                            float(value)
                            numeric_count += 1
                        except (ValueError, TypeError):
                            string_count += 1
                    
                    if numeric_count > 0 and string_count > 0:
                        mixed_type_columns.append(column)
        
        return mixed_type_columns
    
    def _detect_outliers(self, df_numeric: pd.DataFrame) -> Dict[str, Dict]:
        """Detect outliers using IQR method"""
        outliers_info = {}
        
        for column in df_numeric.columns:
            Q1 = df_numeric[column].quantile(0.25)
            Q3 = df_numeric[column].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = df_numeric[(df_numeric[column] < lower_bound) | (df_numeric[column] > upper_bound)]
            outlier_count = len(outliers)
            
            if outlier_count > 0:
                outlier_percentage = (outlier_count / len(df_numeric)) * 100
                outliers_info[column] = {
                    'count': outlier_count,
                    'percentage': round(outlier_percentage, 2),
                    'lower_bound': lower_bound,
                    'upper_bound': upper_bound,
                    'min_outlier': outliers[column].min(),
                    'max_outlier': outliers[column].max()
                }
        
        return outliers_info
    
    def _check_cardinality(self, df: pd.DataFrame) -> Dict[str, Dict]:
        """Check cardinality of categorical columns"""
        cardinality_info = {}
        
        for column in df.columns:
            unique_count = df[column].nunique()
            total_count = len(df)
            cardinality_ratio = unique_count / total_count if total_count > 0 else 0
            
            cardinality_info[column] = {
                'unique_values': unique_count,
                'total_values': total_count,
                'cardinality_ratio': round(cardinality_ratio, 4),
                'most_frequent': df[column].mode().iloc[0] if len(df[column].mode()) > 0 else None,
                'most_frequent_count': df[column].value_counts().iloc[0] if len(df[column].value_counts()) > 0 else 0
            }
        
        return cardinality_info
    
    def _validate_value_ranges(self, df: pd.DataFrame) -> List[str]:
        """Validate value ranges for specific business logic"""
        range_issues = []
        
        # Check for negative values in columns that should be positive
        positive_columns = ['tenure', 'MonthlyCharges', 'TotalCharges']
        for column in positive_columns:
            if column in df.columns:
                negative_count = (df[column] < 0).sum()
                if negative_count > 0:
                    range_issues.append(f"Found {negative_count} negative values in '{column}' (should be positive)")
        
        # Check for unrealistic tenure values
        if 'tenure' in df.columns:
            max_tenure = df['tenure'].max()
            if max_tenure > 100:  # Assuming 100 months is unrealistic
                range_issues.append(f"Unrealistic tenure values found (max: {max_tenure} months)")
        
        # Check for unrealistic charge values
        if 'MonthlyCharges' in df.columns:
            max_monthly = df['MonthlyCharges'].max()
            if max_monthly > 200:  # Assuming $200+ is unusually high
                range_issues.append(f"Unusually high MonthlyCharges found (max: ${max_monthly})")
        
        # Check for consistency between MonthlyCharges and TotalCharges
        if 'MonthlyCharges' in df.columns and 'TotalCharges' in df.columns and 'tenure' in df.columns:
            # TotalCharges should be approximately MonthlyCharges * tenure (with some tolerance)
            df_clean = df.dropna(subset=['MonthlyCharges', 'TotalCharges', 'tenure'])
            expected_total = df_clean['MonthlyCharges'] * df_clean['tenure']
            ratio = df_clean['TotalCharges'] / expected_total
            
            inconsistent_count = ((ratio < 0.5) | (ratio > 2.0)).sum()
            if inconsistent_count > 0:
                inconsistent_percentage = (inconsistent_count / len(df_clean)) * 100
                if inconsistent_percentage > 5:
                    range_issues.append(f"Inconsistent MonthlyCharges/TotalCharges relationship in {inconsistent_percentage:.1f}% of records")
        
        return range_issues
    
    def validate_target_variable(self, df: pd.DataFrame, target_column: str = 'Churn') -> Dict[str, Any]:
        """Validate the target variable"""
        target_validation = {
            'valid': True,
            'issues': []
        }
        
        if target_column not in df.columns:
            target_validation['valid'] = False
            target_validation['issues'].append(f"Target column '{target_column}' not found")
            return target_validation
        
        # Check for missing values in target
        missing_target = df[target_column].isnull().sum()
        if missing_target > 0:
            target_validation['issues'].append(f"Missing values in target column: {missing_target}")
            if missing_target / len(df) > 0.05:  # More than 5% missing
                target_validation['valid'] = False
        
        # Check class distribution
        value_counts = df[target_column].value_counts()
        target_validation['class_distribution'] = value_counts.to_dict()
        
        # Check for class imbalance
        if len(value_counts) == 2:  # Binary classification
            minority_class_ratio = value_counts.min() / value_counts.sum()
            target_validation['class_balance_ratio'] = round(minority_class_ratio, 4)
            
            if minority_class_ratio < 0.1:  # Less than 10% minority class
                target_validation['issues'].append(f"Severe class imbalance detected. Minority class: {minority_class_ratio:.1%}")
            elif minority_class_ratio < 0.3:  # Less than 30% minority class
                target_validation['issues'].append(f"Class imbalance detected. Minority class: {minority_class_ratio:.1%}")
        
        self.validation_results['target'] = target_validation
        logger.info(f"Target variable validation: {'PASSED' if target_validation['valid'] else 'FAILED'}")
        
        return target_validation
    
    def generate_validation_report(self) -> Dict[str, Any]:
        """Generate comprehensive validation report"""
        return {
            'validation_results': self.validation_results,
            'quality_issues': self.quality_issues,
            'overall_status': 'PASSED' if len(self.quality_issues) == 0 else 'FAILED',
            'recommendations': self._generate_recommendations()
        }
    
    def _generate_recommendations(self) -> List[str]:
        """Generate recommendations based on validation results"""
        recommendations = []
        
        # Missing values recommendations
        if 'quality' in self.validation_results and 'missing_values' in self.validation_results['quality']:
            missing_info = self.validation_results['quality']['missing_values']
            if missing_info['percentage'] > 5:
                recommendations.append("Consider imputation strategies for missing values or remove rows/columns with high missing rates")
        
        # Duplicate recommendations
        if 'quality' in self.validation_results and 'duplicates' in self.validation_results['quality']:
            duplicate_info = self.validation_results['quality']['duplicates']
            if duplicate_info['percentage'] > 1:
                recommendations.append("Remove duplicate rows to improve data quality")
        
        # Outlier recommendations
        if 'quality' in self.validation_results and 'outliers' in self.validation_results['quality']:
            recommendations.append("Investigate outliers - consider winsorization, transformation, or removal based on business context")
        
        # Class imbalance recommendations
        if 'target' in self.validation_results and 'class_balance_ratio' in self.validation_results['target']:
            if self.validation_results['target']['class_balance_ratio'] < 0.3:
                recommendations.append("Address class imbalance using techniques like SMOTE, undersampling, or class weights")
        
        return recommendations

# Expected schema for telecom churn dataset
TELECOM_CHURN_SCHEMA = {
    'customerID': 'categorical',
    'gender': 'categorical',
    'SeniorCitizen': 'numeric',
    'Partner': 'categorical',
    'Dependents': 'categorical',
    'tenure': 'numeric',
    'PhoneService': 'categorical',
    'MultipleLines': 'categorical',
    'InternetService': 'categorical',
    'OnlineSecurity': 'categorical',
    'OnlineBackup': 'categorical',
    'DeviceProtection': 'categorical',
    'TechSupport': 'categorical',
    'StreamingTV': 'categorical',
    'StreamingMovies': 'categorical',
    'Contract': 'categorical',
    'PaperlessBilling': 'categorical',
    'PaymentMethod': 'categorical',
    'MonthlyCharges': 'numeric',
    'TotalCharges': 'numeric',
    'Churn': 'categorical'
}

def validate_churn_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Convenience function to validate churn dataset"""
    validator = DataValidator()
    
    # Schema validation
    validator.validate_schema(df, TELECOM_CHURN_SCHEMA)
    
    # Data quality validation
    validator.validate_data_quality(df)
    
    # Target variable validation
    validator.validate_target_variable(df, 'Churn')
    
    # Generate report
    report = validator.generate_validation_report()
    
    logger.info(f"Dataset validation completed. Status: {report['overall_status']}")
    
    return report
