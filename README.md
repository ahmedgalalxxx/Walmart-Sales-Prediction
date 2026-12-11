# Walmart Sales Prediction

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ahmedgalalxxx/Walmart-Sales-Prediction/blob/main/Walmart_Sales_Prediction_Colab.ipynb)

A machine learning project to predict Walmart weekly sales based on store information, holiday flags, temperature, fuel prices, CPI, and unemployment rate.

**Quick Start:** Click the "Open in Colab" badge above to run the complete project in your browser.

## Project Overview

This project uses historical sales data from Walmart stores to build predictive models that forecast future weekly sales from macroeconomic and store-level features.

## Dataset

The dataset (`Walmart.csv`) contains **6,435 records** with the following features:

- **Store**: Store number identifier
- **Date**: Week of sales (MM-DD-YYYY format)
- **Weekly_Sales**: Sales for the given store in that week (target variable)
- **Holiday_Flag**: Binary indicator (1 if special holiday week, 0 otherwise)
- **Temperature**: Average temperature in the region (°F)
- **Fuel_Price**: Cost of fuel in the region ($/gallon)
- **CPI**: Consumer Price Index
- **Unemployment**: Unemployment rate (%)

## Getting Started

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation
```bash
git clone https://github.com/ahmedgalalxxx/Walmart-Sales-Prediction.git
cd Walmart-Sales-Prediction
pip install -r requirements.txt
```

### Running the Project
1. **Exploratory Data Analysis:** run the EDA notebook in `notebooks/`
2. **Model Training:** run the model training notebook in `notebooks/`
3. **Make Predictions:** use `predict.py` for new predictions

## Project Structure
```
Walmart-Sales-Prediction/
├── Walmart.csv                              # Dataset
├── requirements.txt                         # Python dependencies
├── notebooks/
│   ├── 01_EDA.ipynb                         # Exploratory Data Analysis
│   └── 02_Model_Training.ipynb              # Model development and evaluation
├── src/
│   ├── data_preprocessing.py                # Data cleaning and feature engineering
│   ├── model_training.py                    # Model training functions
│   └── model_evaluation.py                  # Model evaluation utilities
├── models/                                  # Trained models
├── results/                                 # Visualizations and reports
├── predict.py                               # Inference script
└── model_comparison_results.csv             # Model comparison output
```

## Methodology

### 1. Exploratory Data Analysis (EDA)
- Data quality assessment
- Statistical analysis of features
- Visualization of sales patterns
- Correlation analysis
- Holiday impact analysis

### 2. Data Preprocessing
- Date feature extraction (year, month, week, day)
- Handling missing values
- Feature scaling/normalization
- Train-test split

### 3. Feature Engineering
- Time-based features (seasonal patterns)
- Lag features (previous week's sales)
- Rolling statistics (moving averages)
- Interaction features

### 4. Model Development
Models compared:
- Linear Regression (baseline)
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor

### 5. Model Evaluation
Evaluated using R², MAE, RMSE, and MAPE.

## 📈 Results

Results below are taken from the project report (*Walmart Satış Tahmini – Makine Öğrenmesi Projesi*, Ahmed Algebaly – 2022123159, Buse Özyurt – 2023123379).

**Best model: Gradient Boosting Regressor**

### Setup
- 6,435 weekly records, 45 stores, Feb 2010 – Oct 2012, no missing values
- 17 features: date features (Year, Month, Week, Day, DayOfWeek, Quarter, Month_Sin/Cos), `Sales_Lag_1`, `Sales_Lag_2`, `Sales_Rolling_Mean_4`, plus the original variables
- 80/20 split (5,148 train / 1,287 test), `random_state=42`, `StandardScaler` on numeric features

### Model comparison (test set)

| Model | Train R² | Test R² | MAE ($) | RMSE ($) | MAPE (%) |
|---|---:|---:|---:|---:|---:|
| Linear Regression | 0.9691 | 0.9711 | 59,066 | 96,569 | 5.88 |
| Decision Tree | 0.9862 | 0.9747 | 55,247 | 90,240 | 5.28 |
| Random Forest | 0.9927 | 0.9810 | 44,367 | 78,241 | 4.20 |
| **Gradient Boosting** | 0.9967 | **0.9915** | **33,124** | **52,259** | **3.34** |
| XGBoost | 0.9957 | 0.9905 | 35,365 | 55,310 | 3.70 |

Gradient Boosting explains 99.15% of the variance in weekly sales with a 3.34% mean absolute percentage error (~$33,000 MAE on an average of ~$1.05M weekly sales).

### Key findings
- **Holiday effect:** average holiday-week sales ($1,122,888) are clearly higher than normal weeks ($1,041,256).
- **Seasonality:** sales peak in November–December; month/week features capture it.
- **Weak external drivers:** Temperature, Fuel_Price, CPI and Unemployment have low linear correlation with sales (|r| < 0.11); Store has the strongest correlation (-0.33).
- **Feature engineering:** lag and rolling-mean features significantly improve performance.
- **Overfitting:** the Train–Test R² gap is below 2% for all models.

### Basic statistics

| Variable | Mean | Std | Min | Max |
|---|---:|---:|---:|---:|
| Weekly_Sales | $1,046,965 | $564,367 | $209,986 | $3,818,686 |
| Temperature | 60.7°F | 18.4 | -2.1 | 100.1 |
| Fuel_Price | $3.36 | 0.46 | 2.47 | 4.47 |
| CPI | 171.58 | 39.36 | 126.06 | 227.23 |
| Unemployment | 8.00% | 1.88 | 3.88 | 14.31 |

### Future work
- Deep learning models (LSTM, GRU)
- External factors (competition, promotions)
- Real-time forecasting system
- Store-specific models
- Further ensemble methods

Charts are in `results/` (e.g. `viz_01_sales_distribution.png`, `viz_02_time_series.png`, `viz_03_correlations.png`, `viz_06_model_comparison.png`, `overfitting_analysis.png`).

## Technologies Used
- **Python 3.8+**
- **Pandas** — data manipulation and analysis
- **NumPy** — numerical computations
- **Matplotlib & Seaborn** — data visualization
- **Scikit-learn** — machine learning models and utilities
- **XGBoost** — gradient boosting
- **Jupyter** — interactive notebooks

## Contributing
Contributions are welcome — feel free to submit a pull request.

## License
This project is open source and available under the MIT License.

## Author
**Ahmed Elgebaly** — [GitHub: @ahmedgalalxxx](https://github.com/ahmedgalalxxx)

## Acknowledgments
- Dataset source: Walmart Store Sales Forecasting (Kaggle)
- Thanks to the open-source community
