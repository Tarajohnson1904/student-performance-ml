import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# Load dataset
data = pd.read_csv("student_data.csv")
print(data.head())

# Convert text to numbers - one-hot encoding
data = pd.get_dummies(data, drop_first=True)

# Target - Final Grade
y = data["G3"]

# Features - All except G3
X = data.drop("G3", axis=1)

# Split - 80% Train, 20% Test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model - Random Forest
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("R2 Score:", r2_score(y_test, y_pred))

# Cross-validation - 5 folds
scores = cross_val_score(model, X, y, cv=5)
print("Cross-validation:", scores.mean())
