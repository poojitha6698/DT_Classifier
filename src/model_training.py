from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import GridSearchCV


def train_models(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # ==========================================
    # PRE PRUNING
    # ==========================================

    pre_params = {

        'criterion': ['gini', 'entropy'],

        'max_depth': [3,5,7,10],

        'min_samples_split': [2,5,10],

        'min_samples_leaf': [1,2,4]
    }

    pre_model = DecisionTreeClassifier(random_state=42)

    pre_grid = GridSearchCV(
        estimator=pre_model,
        param_grid=pre_params,
        cv=5,
        scoring='accuracy',
        n_jobs=-1
    )

    pre_grid.fit(X_train, y_train)

    best_pre_model = pre_grid.best_estimator_

    print("Best Pre-Pruning Parameters:")
    print(pre_grid.best_params_)

    # ==========================================
    # POST PRUNING
    # ==========================================

    post_params = {

        'criterion': ['gini', 'entropy'],

        'ccp_alpha': [0.0, 0.001, 0.01, 0.1]
    }

    post_model = DecisionTreeClassifier(random_state=42)

    post_grid = GridSearchCV(
        estimator=post_model,
        param_grid=post_params,
        cv=5,
        scoring='accuracy',
        n_jobs=-1
    )

    post_grid.fit(X_train, y_train)

    best_post_model = post_grid.best_estimator_

    print("Best Post-Pruning Parameters:")
    print(post_grid.best_params_)

    return (
        best_pre_model,
        best_post_model,
        X_train,
        X_test,
        y_train,
        y_test
    )