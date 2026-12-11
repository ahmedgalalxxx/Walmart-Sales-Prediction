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

Numbers below are the verified output of the executed notebook (`model_comparison_results.csv`).

**Best model: Random Forest Regressor**

| Metric | Value |
|---|---:|
| R² Score | 0.9620 (96.2% of variance explained) |
| MAE | $55,415.24 |
| RMSE | $110,584.13 |
| MAPE | 5.05% |

### Setup
- 6,435 weekly records, 45 stores, Feb 2010 – Oct 2012, no missing values
- 17 features: date features, `Sales_Lag_1`, `Sales_Lag_2`, `Sales_Rolling_Mean_4`, plus the original variables
- 80/20 split (5,148 train / 1,287 test), `StandardScaler` on 9 numeric features

### Model comparison (test set)

| Model | Train R² | Test R² | MAE ($) | RMSE ($) | MAPE (%) |
|---|---:|---:|---:|---:|---:|
| **Random Forest** | 0.9757 | **0.9620** | **55,415** | **110,584** | **5.05** |
| Linear Regression | 0.9599 | 0.9605 | 61,616 | 112,779 | 6.23 |
| Decision Tree | 0.9662 | 0.9572 | 65,061 | 117,439 | 6.04 |

Gradient Boosting and XGBoost were also evaluated in `model_comparison_results.csv` (Test R² 0.9078 and 0.8814).

### Key findings
- **Holiday effect:** holiday-week average sales ($1,122,888) exceed normal weeks ($1,041,256).
- **Seasonality:** sales peak in November–December.
- **Weak external drivers:** correlation with Weekly_Sales: Unemployment -0.106, CPI -0.073, Temperature -0.064, Holiday_Flag 0.037, Fuel_Price 0.010.
- **Generalization:** Train–Test R² gap is under 2% for all three models.
- **Caveat:** lag/rolling features are used with a random split, which can inflate scores; a chronological split is recommended for a realistic estimate.

### Charts

![Sales distribution](results/viz_01_sales_distribution.png)
![Time series](results/viz_02_time_series.png)
![Correlations](results/viz_03_correlations.png)
![Store analysis](results/viz_04_store_analysis.png)
![Environmental factors](results/viz_05_environmental_factors.png)
![Model comparison](results/viz_06_model_comparison.png)
![Prediction quality](results/viz_07_prediction_quality.png)
![Feature importance](results/viz_08_feature_importance.png)
![Holiday impact](results/viz_09_holiday_impact.png)
![Overfitting analysis](results/overfitting_analysis.png)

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
