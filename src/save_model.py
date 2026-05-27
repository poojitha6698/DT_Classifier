import joblib

def save_models(pre_model, post_model, scaler):

    joblib.dump(
        pre_model,
        'saved_models/pre_pruning_model.pkl'
    )

    joblib.dump(
        post_model,
        'saved_models/post_pruning_model.pkl'
    )

    joblib.dump(
        scaler,
        'saved_models/scaler.pkl'
    )

    print("Models Saved Successfully")