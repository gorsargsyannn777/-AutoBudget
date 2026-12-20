# 🚗 AutoBudget

**AI-powered vehicle auction price prediction, import cost estimation, and damage analysis.**

AutoBudget is a web application designed to help users make informed decisions when purchasing vehicles from US automotive auctions and importing them to Armenia.

## 🌐 Live Website

**[Visit AutoBudget](https://autobudget-o34j.onrender.com/#calculator)**

## 🎯 Project Objectives

- Predict final vehicle auction prices using Machine Learning.
- Estimate the total cost of importing vehicles to Armenia.
- Detect visible vehicle damage using Computer Vision.
- Help buyers evaluate potential expenses before participating in auctions.

## 🚀 Main Features

### 📊 Auction Price Prediction

Predicts the final auction price based on six vehicle and auction characteristics:

- Make
- Model
- Manufacturing year
- Auction platform
- Damage type
- Auction location

The system provides an estimated auction price and a prediction interval.

### 💰 Import Cost Calculator

Estimates vehicle import expenses, including:

- Vehicle purchase price
- Transportation costs
- Customs duties
- Applicable taxes and additional expenses

The calculator integrates shipping reference rates and exchange rates from the Central Bank of Armenia.

### 🔍 AI Damage Detection

Analyzes uploaded vehicle images using Computer Vision to:

- Identify visible vehicle damage.
- Detect affected vehicle parts.
- Display visual detection results.
- Match identified parts with available replacement prices.

## 📁 Dataset

Historical automotive auction records collected from **CarBids.info**, covering Copart and IAAI auctions.

| Dataset characteristic | Value |
|---|---:|
| Total observations | 91,707 |
| Original features | 11 |
| Collection period | February – December 2026 |
| Auction platforms | Copart & IAAI |
| Target variable | Final bid price (USD) |

Data was collected using Selenium and BeautifulSoup.

## 🧠 Machine Learning Workflow

1. Data collection through web scraping
2. Data understanding and statistical analysis
3. Data cleaning and missing value handling
4. Outlier detection using IQR
5. Feature engineering and transformation
6. Categorical encoding and feature scaling experiments
7. Exploratory Data Analysis (EDA)
8. Chronological dataset splitting
9. Model training and comparison
10. Model evaluation and feature importance analysis
11. Prediction interval calibration
12. Web application integration

## 📈 Machine Learning Models

The following regression models were evaluated:

- Dummy Regressor — Baseline
- Ridge Regression
- Random Forest Regressor
- Histogram Gradient Boosting Regressor

The best-performing model was selected based on validation Mean Absolute Error (MAE).

## 🏆 Research Results

| Metric | Result |
|---|---:|
| Selected model | Histogram Gradient Boosting |
| Test observations | 8,932 |
| Mean Absolute Error (MAE) | $2,377 |
| R² Score | 0.541 |
| Target prediction interval coverage | 80% |

Feature importance analysis identified the vehicle's manufacturing year, make, and model as the strongest predictors in the evaluated model.

## 🛠️ Technologies

| Category | Technologies |
|---|---|
| Backend | Python, Flask |
| Frontend | HTML, CSS, JavaScript |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Web Scraping | Selenium, BeautifulSoup |
| Computer Vision | Roboflow, RF-DETR integration |
| Research Environment | Jupyter Notebook, Google Colab |
| Deployment | Render |
| Model Serialization | Joblib |

## 📂 Project Structure

```
AutoBudget/
├── app.py
├── train.py
├── Train_Auction.ipynb
├── requirements.txt
├── static/
└── data/
    ├── auction_sales.csv
    ├── auction.joblib
    ├── shipping_rates.reference.csv
    └── parts_prices.example.csv
```

## ⚙️ Local Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the Flask application:

```bash
python3 app.py
```

Open http://127.0.0.1:8000 in your browser.

## 🔬 Future Improvements

- Expand the historical auction dataset.
- Include mileage and additional vehicle characteristics.
- Improve prediction accuracy.
- Expand vehicle parts pricing coverage.
- Improve damage detection and repair cost estimation.

## 📌 Disclaimer

AutoBudget provides data-driven estimates for research and informational purposes. Actual auction prices, transportation expenses, customs duties, and repair costs may vary.

---

**AutoBudget — Combining Machine Learning, Computer Vision, and automotive market analytics.**
