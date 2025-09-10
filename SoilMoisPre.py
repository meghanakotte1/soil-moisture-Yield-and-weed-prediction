# Import required libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

# Step 1: Load the dataset
file_path = "soilmoisture_dataset.csv"  # Update with your file path
data = pd.read_csv(file_path)

# Step 2: Preprocess the data
# Drop rows with missing values
data = data.dropna()

# Convert 'datetime' column to a proper datetime format
data['datetime'] = pd.to_datetime(data['datetime'], errors='coerce')
data = data.dropna(subset=['datetime'])  # Drop rows with invalid datetime values

# Extract useful date features (optional)
data['month'] = data['datetime'].dt.month
data['day'] = data['datetime'].dt.day

# Define target variable (soil moisture)
target = data['soil_moisture']

# Define features (drop unnecessary columns like index and datetime)
features = data.drop(columns=['index', 'datetime', 'soil_moisture'])

# Standardize the feature data
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# Step 3: Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(features_scaled, target, test_size=0.2, random_state=42)

# Step 4: Train the LightGBM model
model = LGBMRegressor(random_state=42, n_estimators=100, learning_rate=0.1)
model.fit(X_train, y_train)

# Step 5: Make predictions
y_pred = model.predict(X_test)

# Step 6: Evaluate the model
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R² Score: {r2:.2f}")

# Step 7: Plot actual vs predicted values
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.7, color='blue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linestyle='--')
plt.xlabel("Actual Soil Moisture")
plt.ylabel("Predicted Soil Moisture")
plt.title("Actual vs Predicted Soil Moisture")
plt.show()
