# 📊 Enhanced Customer Churn Prediction Application

A comprehensive machine learning application for predicting customer churn with advanced analytics, model explainability, and interactive visualizations.

## 🌟 Features

### 🔮 Prediction Capabilities
- **Multiple ML Models**: Random Forest, XGBoost, Logistic Regression, SVM
- **Real-time Predictions**: Interactive prediction interface
- **Model Comparison**: Side-by-side performance analysis
- **Hyperparameter Tuning**: Automated model optimization

### 📊 Data Analytics & Visualization  
- **Interactive Dashboard**: Comprehensive overview with key metrics
- **Advanced Visualizations**: Plotly-based interactive charts
- **Customer Segmentation**: Automated customer clustering and analysis
- **Data Quality Assessment**: Built-in data validation and profiling

### 🧠 Model Explainability
- **SHAP Integration**: Feature importance and contribution analysis
- **Individual Predictions**: Detailed explanation for each prediction
- **Global Feature Importance**: Model-wide feature analysis
- **Dependency Plots**: Understanding feature relationships

### 🎨 User Experience
- **Multi-page Application**: Organized navigation with Streamlit
- **Professional UI**: Custom styling and responsive design
- **Error Handling**: Comprehensive error management and user feedback
- **Performance Optimization**: Caching for improved speed

### 🔧 Production Ready
- **Docker Support**: Complete containerization setup
- **Logging System**: Structured logging with rotation
- **Data Validation**: Comprehensive input validation
- **Configuration Management**: Centralized settings

## 🏗️ Project Structure

```
churnproject/
├── enhanced_churn_app.py          # Main Streamlit application
├── config.py                      # Configuration settings
├── data_preprocessing.py          # Data processing and feature engineering
├── models.py                      # Machine learning models
├── visualizations.py              # Interactive visualizations
├── explainability.py              # Model interpretability (SHAP)
├── data_validation.py             # Data quality validation
├── logging_utils.py               # Logging configuration
├── requirements.txt               # Python dependencies
├── Dockerfile                     # Docker container configuration
├── docker-compose.yml             # Docker Compose setup
├── .dockerignore                  # Docker ignore file
├── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Dataset
├── logs/                          # Application logs
└── models/                        # Saved model files
```

## 🚀 Quick Start

### Option 1: Local Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/areen1608/churnproject.git
   cd churnproject
   ```

2. **Create virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the application**
   ```bash
   streamlit run enhanced_churn_app.py
   ```

5. **Open your browser** and navigate to `http://localhost:8501`

### Option 2: Docker Deployment

1. **Clone the repository**
   ```bash
   git clone https://github.com/areen1608/churnproject.git
   cd churnproject
   ```

2. **Build and run with Docker Compose**
   ```bash
   docker-compose up --build
   ```

3. **Access the application** at `http://localhost:8501`

### Option 3: Docker Manual Build

1. **Build the Docker image**
   ```bash
   docker build -t churn-prediction-app .
   ```

2. **Run the container**
   ```bash
   docker run -p 8501:8501 churn-prediction-app
   ```

## 📱 Application Pages

### 🏠 Dashboard
- **Key Metrics**: Total customers, churn rate, average charges
- **Data Overview**: Quick insights and data quality metrics
- **Visual Summary**: Churn distribution and key statistics

### 📊 Data Analysis
- **Dataset Overview**: Shape, data types, missing values
- **Feature Distributions**: Interactive histograms
- **Correlation Analysis**: Heatmap visualization
- **Categorical Analysis**: Churn rates by categories
- **Numerical Analysis**: Box plots by churn status

### 🤖 Model Training
- **Multiple Algorithms**: Train and compare 4 different models
- **Performance Metrics**: Accuracy, precision, recall, F1-score
- **Feature Importance**: Tree-based model feature rankings
- **Best Model Selection**: Automatic selection based on performance

### 🔮 Predictions
- **Interactive Form**: Input customer details
- **Real-time Predictions**: Instant churn prediction
- **Confidence Scores**: Probability estimates
- **Actionable Recommendations**: Suggestions based on prediction

### 📈 Model Comparison
- **Detailed Analysis**: Confusion matrices, ROC curves
- **Performance Visualization**: Side-by-side comparisons
- **Precision-Recall Curves**: Model performance analysis
- **Metric Breakdown**: Comprehensive performance metrics

### 🎯 Customer Segmentation
- **Automated Segmentation**: Tenure and charge-based segments
- **Risk Analysis**: Churn rate by segment
- **Business Insights**: Actionable segment analysis
- **Visual Heatmaps**: Segment performance visualization

## 🔧 Configuration

The application uses centralized configuration in `config.py`:

### Model Configuration
- Hyperparameter grids for each algorithm
- Cross-validation settings
- Random state for reproducibility

### Data Processing
- Feature engineering toggles
- Preprocessing parameters
- Validation split ratios

### UI/UX Settings
- Streamlit page configuration
- Color schemes and styling
- Visualization parameters

## 📊 Data Requirements

The application expects a telecom churn dataset with the following columns:

**Categorical Features:**
- `customerID`, `gender`, `Partner`, `Dependents`
- `PhoneService`, `MultipleLines`, `InternetService`
- `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`
- `TechSupport`, `StreamingTV`, `StreamingMovies`
- `Contract`, `PaperlessBilling`, `PaymentMethod`
- `Churn` (target variable)

**Numerical Features:**
- `SeniorCitizen`, `tenure`, `MonthlyCharges`, `TotalCharges`

## 🔍 Model Details

### Algorithms Implemented
1. **Random Forest**: Ensemble learning with feature importance
2. **XGBoost**: Gradient boosting with advanced regularization
3. **Logistic Regression**: Linear model with probability estimates
4. **Support Vector Machine**: Non-linear classification with RBF kernel

### Feature Engineering
- **Ratio Features**: Monthly charges to tenure ratios
- **Binned Features**: Categorical tenure and charge groups
- **Interaction Features**: Combined categorical features
- **Scaling**: StandardScaler for numerical features

### Class Imbalance Handling
- **SMOTE**: Synthetic Minority Over-sampling Technique
- **Balanced Sampling**: Automatic detection and handling
- **Evaluation Metrics**: Focus on F1-score and balanced accuracy

## 📈 Performance Monitoring

### Logging
- **Structured Logging**: JSON format with timestamps
- **Log Rotation**: 10MB files with 14-day retention
- **Multiple Levels**: DEBUG, INFO, WARNING, ERROR

### Data Validation
- **Schema Validation**: Column types and presence
- **Quality Checks**: Missing values, duplicates, outliers
- **Business Rules**: Domain-specific validation
- **Automated Reports**: Comprehensive quality assessment

## 🚨 Troubleshooting

### Common Issues

1. **Memory Issues**
   - Reduce `max_samples` parameter in SHAP calculations
   - Use smaller dataset for development

2. **Slow Performance**
   - Enable Streamlit caching (already implemented)
   - Reduce hyperparameter grid size

3. **Missing Dependencies**
   - Check Python version (3.8+ recommended)
   - Update pip: `pip install --upgrade pip`

4. **Docker Issues**
   - Ensure Docker daemon is running
   - Check port availability (8501)

### Performance Optimization

- **Caching**: All expensive operations are cached
- **Lazy Loading**: Models trained only when needed
- **Efficient Data Types**: Optimized pandas dtypes
- **Parallel Processing**: Multi-core hyperparameter tuning

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Dataset**: Telco Customer Churn Dataset
- **Libraries**: Streamlit, Scikit-learn, XGBoost, SHAP, Plotly
- **Inspiration**: Modern MLOps practices and user-centered design

## 📞 Support

For support, please:
1. Check the troubleshooting section
2. Open an issue on GitHub
3. Review the documentation

---

**Built with ❤️ for better customer retention strategies**
