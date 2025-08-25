# ===============================
# Walmart Sales Forecasting Project (Final Updated Version)
# ===============================

# --- 1. Imports ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import lightgbm as lgb
from statsmodels.tsa.seasonal import seasonal_decompose

import warnings
warnings.filterwarnings("ignore")

# --- 2. Load Dataset ---
train = pd.read_csv("dataset/train.csv")
test = pd.read_csv("dataset/test.csv")
stores = pd.read_csv("dataset/stores.csv")
features = pd.read_csv("dataset/features.csv")

print("Train shape:", train.shape)
print("Features shape:", features.shape)

# --- 3. Merge datasets ---
# Merge stores info
train = train.merge(stores, on="Store", how="left")
test = test.merge(stores, on="Store", how="left")

# Merge features info
train = train.merge(features, on=["Store", "Date", "IsHoliday"], how="left")
test = test.merge(features, on=["Store", "Date", "IsHoliday"], how="left")

# Convert date columns
train['Date'] = pd.to_datetime(train['Date'])
test['Date'] = pd.to_datetime(test['Date'])

# --- 4. Aggregate Sales (Total Weekly Sales across all stores) ---
data = train.groupby("Date")['Weekly_Sales'].sum().reset_index()

# --- 5. Feature Engineering ---
data['Year'] = data['Date'].dt.year
data['Month'] = data['Date'].dt.month
data['Week'] = data['Date'].dt.isocalendar().week

# Lag features
for lag in [1, 2, 4, 12]:
    data[f'lag_{lag}'] = data['Weekly_Sales'].shift(lag)

# Rolling averages
data['roll_mean_4'] = data['Weekly_Sales'].shift(1).rolling(window=4).mean()
data['roll_mean_12'] = data['Weekly_Sales'].shift(1).rolling(window=12).mean()

# Drop missing values after feature engineering
data = data.dropna().reset_index(drop=True)

# --- 6. Train-Test Split ---
train_size = int(len(data) * 0.8)
train_df, test_df = data.iloc[:train_size], data.iloc[train_size:]

X_train, y_train = train_df.drop(['Weekly_Sales', 'Date'], axis=1), train_df['Weekly_Sales']
X_test, y_test = test_df.drop(['Weekly_Sales', 'Date'], axis=1), test_df['Weekly_Sales']

# --- 7. Models ---
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
    "XGBoost": xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, random_state=42),
    "LightGBM": lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, random_state=42)
}

results = {}
predictions = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    results[name] = (rmse, r2)
    predictions[name] = y_pred
    print(f"{name}: RMSE={rmse:.2f}, R2={r2:.2f}")

# --- 8. Visualization: Actual vs Predicted ---
plt.figure(figsize=(14, 6))
plt.plot(test_df['Date'], y_test.values, label="Actual", linewidth=2)

for name, y_pred in predictions.items():
    plt.plot(test_df['Date'], y_pred, label=name)

plt.legend()
plt.title("Actual vs Predicted Sales")
plt.xlabel("Date")
plt.ylabel("Weekly Sales")
plt.show()

# --- 9. Feature Importance (Random Forest) ---
rf_model = models["Random Forest"]
importances = pd.Series(rf_model.feature_importances_, index=X_train.columns)
importances = importances.sort_values(ascending=False)

plt.figure(figsize=(10, 5))
sns.barplot(x=importances.values, y=importances.index)
plt.title("Random Forest Feature Importance")
plt.show()

# --- 10. Seasonal Decomposition ---
decomposition = seasonal_decompose(data['Weekly_Sales'], model='additive', period=52)
decomposition.plot()
plt.show()
