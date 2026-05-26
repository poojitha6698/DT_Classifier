from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV

def train_model(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Hyperparameters
    parameters = {
        'criterion': ['gini', 'entropy'],
        'max_depth': [3,5,7,10],
        'min_samples_split': [2,5,10],
        'min_samples_leaf': [1,2,4]
    }

    dt_model = DecisionTreeClassifier(random_state=42)

    grid_search = GridSearchCV(
        estimator=dt_model,
        param_grid=parameters,
        cv=5,
        scoring='accuracy',
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_

    return best_model, X_train, X_test, y_train, y_test