# ==============================
# STEP 1: Import Libraries
# ==============================
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# ==============================
# STEP 2: Load & Clean Data
# ==============================
@st.cache_data
def load_data():
    df = pd.read_csv(r"C:\Users\AREEN\Desktop\Churn project\WA_Fn-UseC_-Telco-Customer-Churn.csv")  # Ensure file is in same folder
    df.dropna(inplace=True)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(subset=['TotalCharges'], inplace=True)
    return df

df = load_data()

# Encode categorical variables
label_encoders = {}
for column in df.select_dtypes(include=['object']).columns:
    if column != 'customerID':
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le

# ==============================
# STEP 3: Train Model
# ==============================
X = df.drop(['customerID', 'Churn'], axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ==============================
# STEP 4: Streamlit App Layout
# ==============================
st.title("📊 Customer Churn Prediction App")
st.markdown("Predict whether a customer will churn based on their details.")

# Show dataset
if st.checkbox("Show Raw Data"):
    st.write(df.head())

# Show churn distribution
if st.checkbox("Show Churn Distribution"):
    fig, ax = plt.subplots()
    df['Churn'].value_counts().plot(kind='bar', ax=ax)
    plt.title("Churn Distribution")
    st.pyplot(fig)

# ==============================
# STEP 5: User Input for Prediction
# ==============================
st.subheader("Enter Customer Details for Prediction:")

user_input = {}
for col in X.columns:
    if col in label_encoders:
        options = list(label_encoders[col].classes_)
        choice = st.selectbox(f"{col}:", options)
        user_input[col] = label_encoders[col].transform([choice])[0]
    else:
        val = st.number_input(f"{col}:", value=float(X[col].mean()))
        user_input[col] = val

# ==============================
# STEP 6: Prediction
# ==============================
if st.button("Predict Churn"):
    input_df = pd.DataFrame([user_input])
    prediction = model.predict(input_df)[0]
    prediction_label = "Yes" if prediction == 1 else "No"
    st.success(f"Predicted Churn: *{prediction_label}*")

# ==============================
# STEP 7: Model Performance
# ==============================
if st.checkbox("Show Model Performance"):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    st.write(f"*Accuracy:* {acc:.2f}")
    st.text("Classification Report:")
    st.text(classification_report(y_test, y_pred))