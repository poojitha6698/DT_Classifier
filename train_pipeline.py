from src.data_loader import load_data

from src.preprocessing import preprocess_data

from src.feature_engineering import feature_engineering

from src.model_training import train_models

from src.evaluation import evaluate_model

from src.save_model import save_models


# Load Dataset
df = load_data('dataset/Churn_Modelling.csv')

# Preprocessing
df = preprocess_data(df)

# Feature Engineering
X, y, scaler = feature_engineering(df)

# Model Training
(
    pre_model,
    post_model,
    X_train,
    X_test,
    y_train,
    y_test
) = train_models(X, y)

# ==========================================
# PRE PRUNING EVALUATION
# ==========================================

print("\nPRE PRUNING RESULTS")

pre_accuracy, pre_report, pre_matrix = evaluate_model(
    pre_model,
    X_test,
    y_test
)

print("Accuracy:")
print(pre_accuracy)

print(pre_report)

print(pre_matrix)

# ==========================================
# POST PRUNING EVALUATION
# ==========================================

print("\nPOST PRUNING RESULTS")

post_accuracy, post_report, post_matrix = evaluate_model(
    post_model,
    X_test,
    y_test
)

print("Accuracy:")
print(post_accuracy)

print(post_report)

print(post_matrix)

# Save Models
save_models(pre_model, post_model, scaler)