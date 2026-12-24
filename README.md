# 🚲 Bike Sharing Rental Prediction

### Machine Learning | Python | Data Analytics | Streamlit Dashboard

## 📌 About the Project

Bike Sharing Rental Prediction is a Machine Learning-based project developed using Python and Streamlit.

The main objective of this project is to analyze historical bike-sharing rental data and predict the estimated number of bike rentals based on different factors such as temperature, humidity, wind speed, weather conditions, seasons, holidays, and weekdays.

This project provides an interactive and user-friendly dashboard that helps users explore rental trends, understand demand patterns, visualize data, and generate bike rental predictions using Machine Learning algorithms.

## 🎯 Project Objectives

- Analyze historical bike-sharing rental data.
- Predict estimated bike rental demand using Machine Learning.
- Understand the impact of weather conditions on bike rentals.
- Identify seasonal and daily rental patterns.
- Compare different Machine Learning algorithms.
- Display insights through an interactive Streamlit dashboard.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Interactive web application |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Scikit-learn | Machine Learning algorithms |
| Plotly | Interactive data visualization |
| Joblib | Model saving and loading |

## ✨ Key Features

### 1. 📊 Dashboard Overview
- Interactive dashboard.
- Bike rental statistics.
- Historical rental trends.
- Seasonal demand analysis.
- Data visualization.

### 2. 🚲 Bike Rental Prediction
- Predict estimated bike rental demand.
- Interactive input controls.
- Weather-based prediction.
- Date and seasonal features.
- Display predicted rental demand.

### 3. 📈 Data Exploration
- Explore historical bike rental records.
- Analyze weather-related patterns.
- Understand seasonal trends.
- Interactive charts and graphs.
- Data filtering and exploration.

### 4. 🤖 Machine Learning Model Comparison
The project uses three Machine Learning regression algorithms:

- Ridge Regression
- Random Forest Regressor
- Gradient Boosting Regressor

### 5. 📉 Model Performance Evaluation
- R² Score
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Model comparison and selection.

## 🧠 Machine Learning Workflow

1. Dataset collection.
2. Data preprocessing.
3. Feature selection.
4. Categorical encoding and numerical preprocessing.
5. Training and testing data splitting.
6. Machine Learning model training.
7. Model evaluation.
8. Best model selection.
9. Bike rental demand prediction.
10. Dashboard development using Streamlit.

## 📂 Project Structure

```text
bike-sharing-rental-prediction/
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
│
├── data/
│   └── bike_daily.csv
│
└── .streamlit/
    └── config.toml
```

## ⚙️ Installation and Setup

Follow these steps to run the project on your local computer.

### Step 1: Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd bike-sharing-rental-prediction
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install Required Libraries

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 6: Train the Machine Learning Models

```bash
python train.py
```

### Step 7: Run the Streamlit Application

```bash
python -m streamlit run app.py
```

### Step 8: Open the Dashboard

Open the following address in your browser:

```text
http://localhost:8501
```

## 🌐 Live Application

🚀 **Try the Bike Sharing Rental Prediction Dashboard:**

[OPEN LIVE STREAMLIT APPLICATION](bike-sharing-rental-prediction-6gcb8zsf8v5uq3kvtjmfrw.streamlit.app)

## 📊 Dataset Information

This project uses historical daily bike-sharing rental data from the Capital Bikeshare system, covering the years 2011–2012.

The dataset includes features such as:

- Date
- Season
- Holiday
- Weekday
- Weather conditions
- Temperature
- Humidity
- Wind speed
- Daily bike rental count

**Note:** Predictions are based on historical data from 2011–2012 and are intended for educational and analytical demonstration.

## 🚀 Future Improvements

- Real-time bike rental demand forecasting.
- Integration with live weather APIs.
- Advanced Machine Learning algorithms.
- Location-based rental demand analysis.
- Database integration.
- Improved prediction accuracy and monitoring.

## 💡 Applications

- Bike-sharing companies.
- Urban transportation planning.
- Rental demand analysis.
- Smart city applications.
- Data-driven mobility planning.

## 👩‍💻 Author

**Bike Sharing Rental Prediction Project**

Developed using Python, Machine Learning, and Streamlit.

---

### ⭐ Thank You for Visiting!

If you find this project interesting, feel free to explore the live application and its features.
