# -------------------------------------------------------------
# 🏠 Household Energy Analysis and Prediction (All Graphs Inline)
# -------------------------------------------------------------

import sys
sys.stdout.reconfigure(encoding='utf-8')  # ✅ Fix for Windows encoding issue

# Import required libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# ------------------------------
# 1. Create Simulated Household Energy Dataset
# ------------------------------
print("Creating simulated household energy dataset...")

num_households = 100
dates = pd.date_range(start='2025-09-01', end='2025-09-30 23:00:00', freq='H')
num_records = len(dates) * num_households // 10  # Subsample for manageability

household_ids = [f'House_{i+1}' for i in range(num_households)]
data = {
    'Timestamp': np.random.choice(dates, size=num_records),
    'Household_ID': np.random.choice(household_ids, size=num_records),
    'Temperature_C': np.random.normal(20, 5, size=num_records),
    'Humidity_%': np.random.uniform(30, 90, size=num_records),
    'House_Size_sqm': np.random.uniform(50, 200, size=num_records),
    'Num_Occupants': np.random.randint(1, 6, size=num_records),
    'Appliance_Usage': np.random.uniform(0.5, 5.0, size=num_records),
    'Energy_Consumption_kWh': np.zeros(num_records)
}

# Simulate energy consumption (dependent on features)
for i in range(num_records):
    base_energy = 0.1 * data['House_Size_sqm'][i] + 0.5 * data['Num_Occupants'][i] + 0.8 * data['Appliance_Usage'][i]
    weather_effect = 0.05 * data['Temperature_C'][i] + 0.02 * data['Humidity_%'][i]
    noise = np.random.normal(0, 0.5)
    data['Energy_Consumption_kWh'][i] = max(0, base_energy + weather_effect + noise)

df = pd.DataFrame(data)
df['Timestamp'] = pd.to_datetime(df['Timestamp'])

print("✅ Dataset created successfully!\n")

# ------------------------------
# 2. Data Preprocessing
# ------------------------------
print("Preprocessing data...")

df.fillna(df.mean(numeric_only=True), inplace=True)
df['Hour'] = df['Timestamp'].dt.hour
df['Day_of_Week'] = df['Timestamp'].dt.dayofweek
df['Is_Weekend'] = df['Day_of_Week'].isin([5, 6]).astype(int)
df['Month'] = df['Timestamp'].dt.month

daily_energy = df.groupby([df['Timestamp'].dt.date, 'Household_ID'])['Energy_Consumption_kWh'].sum().reset_index()
daily_energy.rename(columns={'Timestamp': 'Date'}, inplace=True)

print("\nSample of daily aggregated data:")
print(daily_energy.head())

# ------------------------------
# 3. Exploratory Data Analysis (EDA)
# ------------------------------
print("\nPerforming EDA...")

print("\nDataset Summary:")
print(df.describe())

# Store all figures to show together later
figures = []

# 🔹 Correlation Matrix
fig1 = plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Matrix of Features')
figures.append(fig1)

# 🔹 Daily Energy Trend
daily_trend = df.groupby(df['Timestamp'].dt.date)['Energy_Consumption_kWh'].mean()
fig2 = plt.figure(figsize=(12, 6))
daily_trend.plot(kind='line', marker='o', color='blue')
plt.title('Average Daily Energy Consumption (kWh)')
plt.xlabel('Date')
plt.ylabel('Energy Consumption (kWh)')
plt.xticks(rotation=45)
figures.append(fig2)

# 🔹 Energy by Hour
hourly_energy = df.groupby('Hour')['Energy_Consumption_kWh'].mean()
fig3 = plt.figure(figsize=(10, 6))
hourly_energy.plot(kind='bar', color='green')
plt.title('Average Energy Consumption by Hour')
plt.xlabel('Hour of Day')
plt.ylabel('Energy Consumption (kWh)')
figures.append(fig3)

# ------------------------------
# 4. Prepare Data for ML
# ------------------------------
print("\nPreparing data for ML...")

features = ['Temperature_C', 'Humidity_%', 'House_Size_sqm', 'Num_Occupants', 'Appliance_Usage', 'Hour', 'Is_Weekend']
X = df[features]
y = df['Energy_Consumption_kWh']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------------
# 5. Train and Evaluate ML Models
# ------------------------------
print("\nTraining and evaluating ML models...")

models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'XGBoost': XGBRegressor(n_estimators=100, random_state=42)
}

results = []

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='r2')

    results.append({
        'Model': name,
        'MSE': mse,
        'R2': r2,
        'CV_R2_Mean': cv_scores.mean(),
        'CV_R2_Std': cv_scores.std()
    })

    # Plot Actual vs Predicted
    fig_model = plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.title(f'{name}: Actual vs Predicted Energy Consumption')
    plt.xlabel('Actual (kWh)')
    plt.ylabel('Predicted (kWh)')
    figures.append(fig_model)

results_df = pd.DataFrame(results)
print("\nModel Performance:")
print(results_df)

# ------------------------------
# 6. Feature Importance (Random Forest)
# ------------------------------
print("\nAnalyzing feature importance...")

rf_model = models['Random Forest']
feature_importance = pd.DataFrame({
    'Feature': features,
    'Importance': rf_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

fig_imp = plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance)
plt.title('Feature Importance for Random Forest')
figures.append(fig_imp)

print("\nFeature Importance:")
print(feature_importance)

# ------------------------------
# 7. Predict Future Energy Consumption
# ------------------------------
print("\nPredicting future energy consumption...")

future_dates = pd.date_range(start='2025-10-01', end='2025-10-07 23:00:00', freq='H')
future_data = {
    'Timestamp': future_dates,
    'Temperature_C': np.random.normal(20, 5, len(future_dates)),
    'Humidity_%': np.random.uniform(30, 90, len(future_dates)),
    'House_Size_sqm': np.random.choice(df['House_Size_sqm'], len(future_dates)),
    'Num_Occupants': np.random.choice(df['Num_Occupants'], len(future_dates)),
    'Appliance_Usage': np.random.uniform(0.5, 5.0, len(future_dates)),
    'Hour': pd.to_datetime(future_dates).hour,
    'Is_Weekend': pd.to_datetime(future_dates).dayofweek.isin([5, 6]).astype(int)
}
df_future = pd.DataFrame(future_data)

X_future = df_future[features]
X_future_scaled = scaler.transform(X_future)
future_predictions = rf_model.predict(X_future_scaled)
df_future['Predicted_Energy_kWh'] = future_predictions

fig_future = plt.figure(figsize=(12, 6))
plt.plot(df_future['Timestamp'], df_future['Predicted_Energy_kWh'], label='Predicted Energy (kWh)', color='purple')
plt.title('Predicted Household Energy Consumption (Next 7 Days)')
plt.xlabel('Timestamp')
plt.ylabel('Energy Consumption (kWh)')
plt.xticks(rotation=45)
plt.legend()
figures.append(fig_future)

# ------------------------------
# 8. Show all graphs at once
# ------------------------------
print("\n📊 Displaying all plots together...")
for fig in figures:
    plt.figure(fig.number)
plt.show()

print("\n✅ Project completed successfully! All graphs are displayed together.")