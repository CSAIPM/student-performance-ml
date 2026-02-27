import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import joblib

# Load data
df = pd.read_csv(r"C:\Users\desal\student-performance-ml\data\students.csv")
X = df[["attendance", "assignments", "quizzes", "study_hours"]]
y = df["final_score"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Evaluate
preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
print(f"MAE: {mae:.2f}")

# Save model
joblib.dump(model, r"C:\Users\desal\student-performance-ml\src\model.joblib")
print("Model saved to src/model.joblib")