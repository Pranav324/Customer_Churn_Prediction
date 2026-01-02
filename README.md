# 📊 Customer Churn Prediction

## 🔍 Overview
Customer churn prediction is a machine learning project aimed at identifying customers who are likely to discontinue a company’s service.  
By analyzing customer demographics, service usage, billing details, and sentiment derived from customer feedback, this project helps businesses take **data-driven retention decisions**.

---

## 🎯 Problem Statement
Customer retention is more cost-effective than acquiring new customers.  
The objective of this project is to build a predictive system that accurately identifies **high-risk churn customers** so that proactive retention strategies can be applied.

---

## ✅ Objectives
- Perform **Exploratory Data Analysis (EDA)** to understand customer behavior
- Handle missing values and perform **data preprocessing**
- Apply **sentiment analysis** on customer feedback
- Perform **feature engineering & encoding**
- Train and evaluate multiple **machine learning models**
- Select the **best-performing model** for churn prediction
- Save the trained model for reuse
- (Optional) Deploy the model using **Streamlit**

---

## 🧠 Machine Learning Models
- Logistic Regression  
- Random Forest Classifier  
- Gradient Boosting Classifier *(Best Performing Model)*  

---

## 🛠️ Tech Stack
- **Language:** Python  
- **Libraries:**  
- pandas
- numpy
- scikit-learn
- joblib
- nltk
- plotly
- lime
- shap
- matplotlib 
- **Model Persistence:** Pickle  
- **Deployment (Optional):** Streamlit  

---

## 📂 Project Structure
customer_churn_prediction/
│
├── app.py # Streamlit application
├── churn_model.pkl # Trained ML model
├── requirements.txt # Project dependencies
├── README.md # Documentation

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/your-username/customer_churn_prediction.git
cd customer_churn_prediction

2️⃣ Install Required Libraries
pip install -r requirements.txt

3️⃣ Run the Application (Optional)
streamlit run app.py

---

📊 Key Features

Cleaned and preprocessed dataset

One-Hot Encoding and feature scaling

Sentiment analysis using TF-IDF

Model comparison and evaluation

Churn probability prediction

Reusable saved ML model

---

📈 Output

Predicts whether a customer will Churn (Yes / No)

Displays churn probability

Helps identify customers requiring retention actions

---

🚀 Future Enhancements

Hyperparameter tuning

Advanced NLP techniques for sentiment analysis

Deep learning models

REST API for real-time predictions

Interactive dashboard

---

🏢 Business Use Cases

Telecom companies

Subscription-based platforms

Banking and finance sector

SaaS products

---

👤 Author

Pranav Bhagwat