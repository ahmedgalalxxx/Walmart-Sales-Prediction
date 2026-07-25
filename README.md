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

**Best model: Random Forest Regressor**

| Metric | Value |
|---|---:|
| R² Score | 0.9620 (96.2% of variance explained) |
| MAE | $55,415.24 |
| RMSE | $110,584.13 |
| MAPE | 5.05% |

The Random Forest model explains over 96% of the variance in weekly sales, with a mean absolute percentage error of ~5%, meaning predictions are typically within 5% of actual weekly sales figures.

Full EDA charts (correlation heatmaps, holiday impact, seasonal trends, store-level breakdowns) are available in `notebooks/01_EDA.ipynb`, and the full model comparison is in `model_comparison_results.csv`.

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
