import joblib

def save_model(model, scaler):

    joblib.dump(model, 'saved_models/decision_tree_model.pkl')

    joblib.dump(scaler, 'saved_models/scaler.pkl')

    print("Model Saved Successfully")