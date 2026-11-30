# AI Assessment 1 – House Price Analysis

Exploring a house price dataset and predicting prices with machine learning in Python.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Heyanbala/AI-Assement-1/blob/main/assement-1.ipynb)

## What it does

1. **Loads and cleans** the house price data (`datas/houseprice.csv`) and saves a processed copy.
2. **Explores the data** with distribution plots, a correlation heatmap, and a map of property prices by location.
3. **Predicts prices** using two models and compares them by MAE and R²:
   - Linear Regression
   - Random Forest Regressor (gave the better results)
4. **Groups houses into segments** using K-Means clustering (with an elbow plot to choose the number of clusters).

## Project structure

```
├── assement-1.ipynb        # Full walkthrough notebook (runs in Colab)
├── codes/
│   ├── main.py             # Analysis, models and clustering
│   └── helper.py           # Loading, cleaning and saving helpers
├── datas/
│   ├── houseprice.csv      # Raw dataset
│   └── processed_data.csv  # Cleaned dataset
├── outputs/
│   ├── graphs/             # Saved plots
│   └── processed_data.csv.json
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
cd codes
python main.py
```

Or open the notebook in Google Colab using the badge above.

## Tools used

Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn
