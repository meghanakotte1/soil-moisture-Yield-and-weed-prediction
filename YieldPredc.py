import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error
import lightgbm as lgb
import matplotlib.pyplot as plt

# Load the dataset
data = pd.read_csv('yield.csv')

# Display the first few rows to understand the structure
print(data.head())

# Select relevant columns (modify based on your dataset)
data = data[['Year', 'Area', 'Item', 'Value']]  # 'Value' is the target variable (yield)

# Handle missing values (if any)
data.dropna(inplace=True)

# Encode categorical variables
encoder_area = LabelEncoder()
encoder_item = LabelEncoder()
data['Area'] = encoder_area.fit_transform(data['Area'])
data['Item'] = encoder_item.fit_transform(data['Item'])

# Split the dataset into features (X) and target (y)
X = data[['Year', 'Area', 'Item']]
y = data['Value']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# LightGBM dataset
train_data = lgb.Dataset(X_train, label=y_train)
test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

# Model parameters
params = {
    'objective': 'regression',
    'metric': 'rmse',
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'num_leaves': 31,
    'verbose': -1
}

# Train the model
model = lgb.train(
    params,
    train_data,
    valid_sets=[train_data, test_data],
    num_boost_round=1000,
    callbacks=[
        lgb.early_stopping(stopping_rounds=50),
        lgb.log_evaluation(period=50)
    ]
)
# Predict on the test set
y_pred = model.predict(X_test)

# Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"Mean Absolute Error: {mae}")
print(f"Root Mean Squared Error: {rmse}")

# Plot feature importance
lgb.plot_importance(model, max_num_features=10)
plt.show()

# Visualize predictions vs. actual values
plt.scatter(y_test, y_pred, alpha=0.5)
plt.xlabel("Actual Yield")
plt.ylabel("Predicted Yield")
plt.title("Actual vs Predicted Yield")
plt.show()
