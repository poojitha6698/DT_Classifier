from sklearn.preprocessing import StandardScaler

def feature_engineering(df):

    X = df.drop('Exited', axis=1)

    y = df['Exited']

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, scaler