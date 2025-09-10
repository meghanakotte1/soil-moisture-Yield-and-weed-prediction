import lightgbm as lgb
from sklearn.metrics import mean_squared_error

# Train LightGBM model
model = lgb.LGBMRegressor()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("MSE:", mean_squared_error(y_test, y_pred))
