# SalesCast Intelligence — Sales Forecasting
website:https://sales-forecasting-analytics-dashboard-xadorpgzutlm5daf4qpwom.streamlit.app/


A complete Streamlit data-science project for exploring historical sales and forecasting future revenue.

## Features
- Executive overview with revenue KPIs
- Historical monthly, quarterly and yearly analysis
- Month-of-year seasonality view
- Recursive multi-step forecasting with Random Forest, Gradient Boosting or Linear Regression
- Actual vs predicted holdout comparison
- MAE, RMSE and MAPE model evaluation
- CSV upload with date/sales column mapping
- Downloadable forecast CSV and sample dataset

## Tech stack
Python · Pandas · NumPy · Scikit-learn · Plotly · Streamlit

## Run locally
1. Install Python 3.10 or newer.
2. Extract the project ZIP and open a terminal in the `salescast_intelligence` folder.
3. Create and activate a virtual environment (recommended).
4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the website:

   ```bash
   streamlit run app.py
   ```

6. Open the local URL shown in the terminal (usually http://localhost:8501).

## CSV format
Your file should contain one date field and one numeric sales/revenue field. In **Data Manager**, upload the file and select the matching columns. Multiple rows on the same date are summed. For monthly forecasting, the app aggregates the input into monthly totals.

Example:

```csv
date,sales
2024-01-01,12500
2024-02-01,13800
2024-03-01,13100
```

## Forecasting approach
The application aggregates source transactions to monthly sales totals, creates lag and rolling-average features, and trains the selected regression model. Future predictions are generated recursively, using each prediction as input to the next forecast step.

Model evaluation uses a chronological 80/20 holdout split (not a random split). MAE and RMSE are reported in the sales currency/unit; MAPE is shown as a percentage and excludes zero-valued actual observations.

## Important notes
- For useful monthly forecasts, provide at least 20 monthly observations; more history is better.
- The demo data is synthetic and is included to demonstrate the dashboard.
- Forecasts are estimates, not guarantees. Validate the model and data quality before using predictions for business decisions.


## Example transaction CSV
The project also includes `data/sales_data_example.csv`, a transaction-level example with columns such as `Sale_Date` and `Sales_Amount`. In Data Manager, these columns are detected automatically. The app groups multiple transactions by date and sums `Sales_Amount` before creating monthly totals.
