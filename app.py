import streamlit as st
import pandas as pd
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt
import requests 
from datetime import datetime

from sklearn import datasets
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

#third-party library used for making various types of : HTTP requests to interact with web services and APIs
#datetime module provides classes for manipulating dates and times in both simple and complex ways. Can help in saving files with timestamps.
#os to handle file paths and directories. Interact with the operating system.
#logs can be used for debugging and tracking the application's behavior over time.

#------------------------------------------------
# Logger
def log(message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {message}")

#session state variables to maintain the state of the application across user interactions.
# Session State Initialization
if "cleaned_saved" not in st.session_state:
    st.session_state.cleaned_saved = False

# Set path to save cleaned datasets
# Folder Setup
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEANED_DIR = os.path.join(BASE_DIR, "data", "cleaned")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEANED_DIR, exist_ok=True)

log("Application started.....")
log(f"Raw directory = {RAW_DIR}")
log(f"Cleaned directory = {CLEANED_DIR}")
#------------------------------------------------

#------------------------------------------------
# Page Configuration
st.set_page_config("End to End SVM", layout="wide")
#set page config used to set the title and layout of the Streamlit app.
# Here, the title is set to "End to End SVM Platform" and the layout is set to "wide" for a broader view.
st.title("End to End SVM Platform")

#Sidebar : Model Settings
st.sidebar.header("SVM Settings")

# kernels
kernel = st.sidebar.selectbox("Kernel", ["linear", "poly", "rbf", "sigmoid"])
# C values (regularization factor)
c = st.sidebar.slider("C Regularization", 0.01, 10.0, 1.0)
gamma = st.sidebar.selectbox("Gamma", ["scale", "auto"])

log(f"SVM Settings - Kernel = {kernel}, C = {c}, Gamma = {gamma}")
#------------------------------------------------

#------------------------------------------------
# Step 1: Data Ingestion
st.header("Step 1: Data Ingestion")
log("Step 1: Data Ingestion started.")
option = st.radio("Choose Data Source", ["Download Dataset","Upload CSV"])

# Initialize variables with None
df = None
raw_path = None
if option == "Download Dataset":
    if st.button("Donwload iris Dataset"):
        log("Downloading iris dataset from sklearn.....")
        #Github link for iris dataset
        url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
        response = requests.get(url)
        # Save raw dataset
        raw_path = os.path.join(RAW_DIR, "iris.csv")
        with open(raw_path, "wb") as f:
            f.write(response.content)
        # Load dataset into dataframe
        df = pd.read_csv(raw_path)
        st.success("Iris Dataset downloaded successfully!")
        log(f"Iris dataset saved at {raw_path}")

if option == "Upload CSV":
    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
    if uploaded_file:
        raw_path = os.path.join(RAW_DIR, uploaded_file.name)
        with open (raw_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        df = pd.read(raw_path)
        st.success("File uploaded successfully!")
        log(f"Uploaded data saved at {raw_path}")
#------------------------------------------------

#------------------------------------------------
# Step 2: EDA

if df is not None:
    st.header("Step 2: Exploratory Data Analysis (EDA)")
    log("Exploratory Data Analysis started.....")
    st.dataframe(df.head())
    st.write("Shape: ", df.shape)
    st.write("Missing values: ", df.isnull().sum())
    #fig is a matplotlib figure object, and ax is an axes object where the heatmap will be drawn.
    fig, ax = plt.subplots()
    sns.heatmap(df.corr(numeric_only = True), annot=True, ax=ax)
    st.pyplot(fig)
    log("EDA completed.....")
#------------------------------------------------
 
#------------------------------------------------
# Step 3: Data Cleaning
if df is not None:
    st.header("Step 3: Data Cleaning")
    log("Data Cleaning started.....")
    strategy = st.selectbox("Select Missing Value Handling Strategy", ["Mean", "Median", "Drop Rows"])
    df_clean = df.copy()
    if strategy == "Drop Rows":
        df_clean = df_clean.dropna()
    else:
        for col in df_clean.select_dtypes(include=np.number):
            if strategy == "Mean":
                df_clean[col] = df_clean[col].fillna(df_clean[col].mean())
            else:
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())
    st.session_state.df_clean = df_clean
    st.success("Data Cleaning completed!")
else:
    st.info("Please complete Step 1 (Data Ingestion) to proceed.....")
#------------------------------------------------

#------------------------------------------------
# Step 4: Save Cleaned Data

if st.button("Save Cleaned Data"):
    if st.session_state.df_clean is None:
        st.error("No cleaned data found complete Step 3 (Data Cleaning) to proceed.....")
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        clean_filename = f"cleaned_dataset_{timestamp}.csv"
        clean_path = os.path.join(CLEANED_DIR, clean_filename)
        st.session_state.df_clean.to_csv(clean_path, index = False)
        st.success(f"Cleaned data saved!")
        st.info(f"Saved at : {clean_path}")
        log(f"Cleaned dataset saved at {clean_path}")
#------------------------------------------------

#------------------------------------------------
# Step 5: Load Cleaned dataset

st.header("Step 5: Load Cleaned Dataset")
clean_files = os.listdir(CLEANED_DIR)
if not clean_files:
    st.warning("No cleaned datsets found. Please save one in Step 4")
    log("No Cleaned dataset available in the terminal")
else:
    selected = st.selectbox("Select Cleaned dataset", clean_files)
    df_model = pd.read_csv(os.path.join(CLEANED_DIR, selected))
    st.success(f"Loaded Dataset : {selected}")
    log(f"Loaded Clean dataset : {selected}.....")
    st.dataframe(df_model.head())
#------------------------------------------------

#------------------------------------------------
# Sttep 6: Train SVM



st.header("Step 6: Train SVM")
log("Step 6 started : SVM Trainig.....")
target = st.selectbox("Select Target Column" ,df_model.columns)
y = df_model[target]
if y.dtype == "object":
    y = LabelEncoder().fit_transform(y)
    log("Target Column encoded.....")
# Select numeric features only
x = df_model.drop(columns = [target])
x = x.select_dtypes(include = np.number)

if x.empty:
    st.error("No numeric features available for training.")
    st.stop()

# Scale features
scaler = StandardScaler()
x = scaler.fit_transform(x)

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)

# SVM Model
model = SVC(kernel = kernel, C=c, gamma = gamma)
model.fit(x_train, y_train)

# Evaluation metrics
y_pred = model.predict(x_test)
acc = accuracy_score(y_test, y_pred)
st.success(f"Accuracy : {acc:.2f}")
log(f"SVM trained successfully | Accuracy = {acc:.2f}.....")

cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap = "Blues", ax=ax)
st.pyplot(fig)



