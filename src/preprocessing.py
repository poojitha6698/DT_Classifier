from sklearn.preprocessing import LabelEncoder

def preprocess_data(df):

    # Drop unnecessary columns
    df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1, inplace=True)

    # Encoding categorical columns
    geo_encoder = LabelEncoder()
    gender_encoder = LabelEncoder()

    df['Geography'] = geo_encoder.fit_transform(df['Geography'])

    df['Gender'] = gender_encoder.fit_transform(df['Gender'])

    return df