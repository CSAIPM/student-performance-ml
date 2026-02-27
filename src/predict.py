import joblib
import pandas as pd

MODEL_PATH = r"C:\Users\desal\student-performance-ml\src\model.joblib"

def predict(input_dict: dict):
    model = joblib.load(MODEL_PATH)

    df = pd.DataFrame([input_dict])
    prediction = model.predict(df)[0]
    return prediction


if __name__ == "__main__":
    sample_input = {
        "attendance": 89,
        "assignments": 68,
        "quizzes": 12,
        "study_hours": 8,   
    }

    pred = predict(sample_input)
    print("Predicted score:", pred)