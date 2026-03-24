import pandas as pd

# Load dataset
data = pd.read_csv("student_data.csv")

print(data.head())

# Convert text to numbers
data = pd.get_dummies(data)

# Target
y = data["G3"]

# Features
X = data.drop("G3", axis=1)

# Split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Model
from sklearn.ensemble import RandomForestRegressor
model = RandomForestRegressor()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
from sklearn.metrics import r2_score
print("R2 Score:", r2_score(y_test, y_pred))

# Cross validation
from sklearn.model_selection import cross_val_score
scores = cross_val_score(model, X, y, cv=5)
print("Cross-validation:", scores.mean())
