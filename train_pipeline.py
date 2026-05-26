from src.data_loader import load_data
from src.preprocessing import preprocess_data
from src.feature_engineering import feature_engineering
from src.model_training import train_model
from src.evaluation import evaluate_model
from src.save_model import save_model

# Load dataset
df = load_data('dataset/Churn_Modelling.csv')

# Preprocessing
df = preprocess_data(df)

# Feature Engineering
X, y, scaler = feature_engineering(df)

# Model Training
model, X_train, X_test, y_train, y_test = train_model(X, y)

# Evaluation
accuracy, report, matrix = evaluate_model(model, X_test, y_test)

print("Accuracy Score:")
print(accuracy)

print("\nClassification Report:")
print(report)

print("\nConfusion Matrix:")
print(matrix)

# Save model
save_model(model, scaler)