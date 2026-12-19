import numpy as np
import joblib
from sklearn.inspection import permutation_importance
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

import os
import pandas as pd

from sklearn.model_selection import train_test_split


def prepare_train_test_data():

    # Step 1: Load the model-ready dataset
    df = pd.read_csv("data/processed/orders_model.csv")

    print("Original dataset shape:", df.shape)

    # Step 2: Check target variable
    target = "refund_requested"

    print("\nOriginal refund class distribution:")
    print(df[target].value_counts().sort_index())

    # Step 3: One-hot encode the segment column
    df = pd.get_dummies(
        df,
        columns=["segment"],
        prefix="segment",
        dtype=int
    )

    # Step 4: Split features and target
    X = df.drop(columns=[target])
    y = df[target]

    # Step 5: Perform 80/20 stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Step 6: Display dataset shapes
    print("\nTraining dataset shape:", X_train.shape)
    print("Testing dataset shape:", X_test.shape)

    # Step 7: Display class counts
    print("\nTraining class distribution:")
    print(y_train.value_counts().sort_index())

    print("\nTesting class distribution:")
    print(y_test.value_counts().sort_index())

    # Step 8: Save train and test datasets
    os.makedirs("data/processed", exist_ok=True)

    train_df = X_train.copy()
    train_df[target] = y_train

    test_df = X_test.copy()
    test_df[target] = y_test

    train_df.to_csv(
        "data/processed/orders_train.csv",
        index=False
    )

    test_df.to_csv(
        "data/processed/orders_test.csv",
        index=False
    )

    print("\nTrain-test split completed successfully!")

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    prepare_train_test_data()


def train_logistic_regression():

    # Step 1: Load saved training and testing datasets
    train_df = pd.read_csv("data/processed/orders_train.csv")
    test_df = pd.read_csv("data/processed/orders_test.csv")

    target = "refund_requested"

    # Step 2: Separate input features and target
    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]

    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]

    # Step 3: Remove identifier and raw date columns
    columns_to_drop = [
        "order_id",
        "customer_id",
        "order_date"
    ]

    X_train = X_train.drop(
        columns=columns_to_drop,
        errors="ignore"
    )

    X_test = X_test.drop(
        columns=columns_to_drop,
        errors="ignore"
    )

    # Step 4: Identify numerical and categorical columns
    numerical_columns = X_train.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    categorical_columns = X_train.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    # Step 5: Create preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                numerical_columns
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns
            )
        ]
    )

    # Step 6: Create Logistic Regression pipeline
    logistic_model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    random_state=42
                )
            )
        ]
    )

    # Step 7: Train the model
    logistic_model.fit(X_train, y_train)

    # Step 8: Make predictions
    y_pred = logistic_model.predict(X_test)

    y_prob = logistic_model.predict_proba(X_test)[:, 1]

    # Step 9: Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(y_test, y_prob)

    cm = confusion_matrix(y_test, y_pred)

    # Step 10: Display results
    print("\n========== BASELINE MODEL ==========")

    baseline_predictions = np.zeros(len(y_test))

    baseline_accuracy = accuracy_score(
        y_test,
        baseline_predictions
    )

    print("Always-No-Refund Accuracy:", round(baseline_accuracy, 4))

    print("\n========== LOGISTIC REGRESSION ==========")

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC AUC:", round(roc_auc, 4))

    print("\nConfusion Matrix:")
    print(cm)

    return logistic_model


def train_ensemble_models():

    # Step 1: Load training and testing data
    train_df = pd.read_csv("data/processed/orders_train.csv")
    test_df = pd.read_csv("data/processed/orders_test.csv")

    target = "refund_requested"

    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]

    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]

    # Step 2: Remove identifier and raw date columns
    columns_to_drop = [
        "order_id",
        "customer_id",
        "order_date"
    ]

    X_train = X_train.drop(columns=columns_to_drop, errors="ignore")
    X_test = X_test.drop(columns=columns_to_drop, errors="ignore")

    # Step 3: Identify feature types
    numerical_columns = X_train.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    categorical_columns = X_train.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    # Step 4: Create preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                numerical_columns
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns
            )
        ]
    )

    # Step 5: Define models
    models = {

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            oob_score=True,
            n_jobs=-1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=200,
            random_state=42,
            eval_metric="logloss",
            n_jobs=-1
        )
    }

    # Step 6: Define 5-fold stratified cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    results = []

    # Step 7: Train and evaluate each model
    for model_name, classifier in models.items():

        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("classifier", classifier)
            ]
        )

        pipeline.fit(X_train, y_train)

        # Training predictions and probabilities
        train_prob = pipeline.predict_proba(X_train)[:, 1]

        # Test predictions and probabilities
        test_pred = pipeline.predict(X_test)
        test_prob = pipeline.predict_proba(X_test)[:, 1]

        # Cross-validation ROC-AUC
        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1
        )

        # Test metrics
        precision = precision_score(
            y_test, test_pred, zero_division=0
        )

        recall = recall_score(
            y_test, test_pred, zero_division=0
        )

        f1 = f1_score(
            y_test, test_pred, zero_division=0
        )

        roc_auc = roc_auc_score(y_test, test_prob)

        train_roc_auc = roc_auc_score(y_train, train_prob)

        # Store results
        results.append({
            "Model": model_name,
            "Test Precision": precision,
            "Test Recall": recall,
            "Test F1": f1,
            "Test ROC-AUC": roc_auc,
            "Training ROC-AUC": train_roc_auc,
            "CV Mean ROC-AUC": cv_scores.mean(),
            "CV Std ROC-AUC": cv_scores.std()
        })

        print(f"\n========== {model_name} ==========")

        print("Test Precision:", round(precision, 4))
        print("Test Recall:", round(recall, 4))
        print("Test F1:", round(f1, 4))
        print("Test ROC-AUC:", round(roc_auc, 4))

        print("Training ROC-AUC:", round(train_roc_auc, 4))

        print("CV Mean ROC-AUC:", round(cv_scores.mean(), 4))
        print("CV Std ROC-AUC:", round(cv_scores.std(), 4))

        if model_name == "Random Forest":
            print("Random Forest OOB Score:", round(
                pipeline.named_steps["classifier"].oob_score_, 4
            ))

    # Step 8: Display comparison table
    results_df = pd.DataFrame(results)

    print("\n========== MODEL COMPARISON ==========")
    print(results_df.round(4).to_string(index=False))

    return results_df


def train_tuned_models():

    # Step 1: Load training and testing data
    train_df = pd.read_csv("data/processed/orders_train.csv")
    test_df = pd.read_csv("data/processed/orders_test.csv")

    target = "refund_requested"

    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]

    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]

    # Step 2: Remove identifier and raw date columns
    columns_to_drop = [
        "order_id",
        "customer_id",
        "order_date"
    ]

    X_train = X_train.drop(columns=columns_to_drop, errors="ignore")
    X_test = X_test.drop(columns=columns_to_drop, errors="ignore")

    # Step 3: Identify numerical and categorical columns
    numerical_columns = X_train.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    categorical_columns = X_train.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    # Step 4: Create preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                numerical_columns
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns
            )
        ]
    )

    # Step 5: Create cross-validation strategy
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # ==========================================
    # RANDOM FOREST - GRID SEARCH
    # ==========================================

    print("\n========== RANDOM FOREST GRID SEARCH ==========")

    rf_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    random_state=42,
                    oob_score=True,
                    n_jobs=-1
                )
            )
        ]
    )

    # At least 2 hyperparameters with 3 values each
    rf_param_grid = {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [None, 10, 20]
    }

    rf_grid = GridSearchCV(
        estimator=rf_pipeline,
        param_grid=rf_param_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        verbose=1
    )

    rf_grid.fit(X_train, y_train)

    print("\nRandom Forest combinations evaluated:",
          len(rf_grid.cv_results_["params"]))

    print("Random Forest Best Parameters:")
    print(rf_grid.best_params_)

    print("Random Forest Best CV Average Precision:",
          round(rf_grid.best_score_, 4))

    # ==========================================
    # XGBOOST - RANDOMIZED SEARCH
    # ==========================================

    print("\n========== XGBOOST RANDOMIZED SEARCH ==========")

    xgb_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                XGBClassifier(
                    random_state=42,
                    eval_metric="logloss",
                    n_jobs=1
                )
            )
        ]
    )

    xgb_param_distributions = {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [3, 4, 5],
        "classifier__learning_rate": [0.03, 0.05, 0.1],
        "classifier__subsample": [0.8, 1.0],
        "classifier__colsample_bytree": [0.8, 1.0],
        "classifier__min_child_weight": [1, 3, 5]
    }

    xgb_random = RandomizedSearchCV(
        estimator=xgb_pipeline,
        param_distributions=xgb_param_distributions,
        n_iter=10,
        scoring="average_precision",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    xgb_random.fit(X_train, y_train)

    print("\nXGBoost combinations evaluated:",
          len(xgb_random.cv_results_["params"]))

    print("XGBoost Best Parameters:")
    print(xgb_random.best_params_)

    print("XGBoost Best CV Average Precision:",
          round(xgb_random.best_score_, 4))

    # ==========================================
    # EVALUATE TUNED MODELS ON TEST DATA
    # ==========================================

    print("\n========== TUNED MODEL TEST RESULTS ==========")

    tuned_models = {
        "Tuned Random Forest": rf_grid.best_estimator_,
        "Tuned XGBoost": xgb_random.best_estimator_
    }

    results = []

    for model_name, model in tuned_models.items():

        test_pred = model.predict(X_test)

        test_prob = model.predict_proba(X_test)[:, 1]

        precision = precision_score(
            y_test, test_pred, zero_division=0
        )

        recall = recall_score(
            y_test, test_pred, zero_division=0
        )

        f1 = f1_score(
            y_test, test_pred, zero_division=0
        )

        roc_auc = roc_auc_score(y_test, test_prob)

        results.append({
            "Model": model_name,
            "Test Precision": precision,
            "Test Recall": recall,
            "Test F1": f1,
            "Test ROC-AUC": roc_auc
        })

        print(f"\n{model_name}")

        print("Test Precision:", round(precision, 4))
        print("Test Recall:", round(recall, 4))
        print("Test F1:", round(f1, 4))
        print("Test ROC-AUC:", round(roc_auc, 4))

    # ==========================================
    # CHAMPION MODEL SELECTION
    # ==========================================

    print("\n========== CHAMPION MODEL ==========")

    if rf_grid.best_score_ >= xgb_random.best_score_:

        champion_name = "Tuned Random Forest"
        champion_model = rf_grid.best_estimator_

        print("Champion:", champion_name)
        print("Reason: Higher cross-validation Average Precision.")

    else:

        champion_name = "Tuned XGBoost"
        champion_model = xgb_random.best_estimator_

        print("Champion:", champion_name)
        print("Reason: Higher cross-validation Average Precision.")

    results_df = pd.DataFrame(results)

    print("\n========== TUNED MODEL COMPARISON ==========")
    print(results_df.round(4).to_string(index=False))

    return {
    "rf_search": rf_grid,
    "xgb_search": xgb_random,
    "champion_name": champion_name,
    "champion_model": champion_model,
    "results": results_df,
    "X_test": X_test,
    "y_test": y_test
}

def evaluate_decision_thresholds(champion_model, X_test, y_test):

    print("\n========== DECISION THRESHOLD ANALYSIS ==========")

    # Step 1: Get refund probabilities
    refund_probabilities = champion_model.predict_proba(X_test)[:, 1]

    # Step 2: Define thresholds
    thresholds = [0.2, 0.3, 0.4, 0.5]

    results = []

    # Step 3: Evaluate each threshold
    for threshold in thresholds:

        # Convert probabilities into binary predictions
        y_pred = (refund_probabilities >= threshold).astype(int)

        # Calculate confusion matrix
        tn, fp, fn, tp = confusion_matrix(
            y_test,
            y_pred
        ).ravel()

        # Calculate metrics
        precision = precision_score(
            y_test,
            y_pred,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            y_pred,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            y_pred,
            zero_division=0
        )

        # Calculate business cost
        total_cost = (fp * 15) + (fn * 120)

        results.append({
            "Threshold": threshold,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "Total Cost (INR)": total_cost
        })

        print(f"\nThreshold: {threshold}")

        print("TN:", tn)
        print("FP:", fp)
        print("FN:", fn)
        print("TP:", tp)

        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1:", round(f1, 4))

        print("Total Cost (INR):", total_cost)

    # Step 4: Create comparison table
    results_df = pd.DataFrame(results)

    print("\n========== THRESHOLD COMPARISON ==========")

    print(results_df.round(4).to_string(index=False))

    # Step 5: Find cheapest threshold
    best_row = results_df.loc[
        results_df["Total Cost (INR)"].idxmin()
    ]

    best_threshold = best_row["Threshold"]

    print("\n========== OPTIMAL THRESHOLD ==========")

    print("Best Threshold:", best_threshold)

    print("Minimum Total Cost (INR):",
          best_row["Total Cost (INR)"])

    return results_df, best_threshold


def analyze_regularization_and_importance():

    print("\n========== REGULARIZATION AND MODEL INTERPRETATION ==========")

    # Step 1: Load training and testing data
    train_df = pd.read_csv("data/processed/orders_train.csv")
    test_df = pd.read_csv("data/processed/orders_test.csv")

    target = "refund_requested"

    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]

    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]

    # Step 2: Remove identifier and date columns
    columns_to_drop = [
        "order_id",
        "customer_id",
        "order_date"
    ]

    X_train = X_train.drop(columns=columns_to_drop, errors="ignore")
    X_test = X_test.drop(columns=columns_to_drop, errors="ignore")

    # Step 3: Identify numerical and categorical features
    numerical_columns = X_train.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    categorical_columns = X_train.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    # Step 4: Create preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                numerical_columns
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns
            )
        ]
    )

    # Fit preprocessing only on training data
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()

    # ==========================================
    # PART A: L1 AND L2 REGULARIZATION
    # ==========================================

    print("\n========== L1 AND L2 REGULARIZATION ==========")

    # L2 Logistic Regression
    l2_model = LogisticRegression(
        l1_ratio=0.0,
        C=1.0,
        solver="lbfgs",
        max_iter=2000,
        random_state=42
    )

    l2_model.fit(X_train_processed, y_train)

    # L1 Logistic Regression
    l1_model = LogisticRegression(
        l1_ratio=0.0,
        C=1.0,
        solver="saga",
        max_iter=5000,
        random_state=42
    )

    l1_model.fit(X_train_processed, y_train)

    # Count coefficients equal to zero
    l2_zero_count = np.sum(l2_model.coef_[0] == 0)

    l1_zero_count = np.sum(l1_model.coef_[0] == 0)

    print("L2 Zero Coefficients:", l2_zero_count)

    print("L1 Zero Coefficients:", l1_zero_count)

    # Identify features removed by L1
    l1_removed_features = feature_names[
        l1_model.coef_[0] == 0
    ]

    print("\nFeatures removed by L1:")

    for feature in l1_removed_features:
        print(feature)

    # ==========================================
    # PART B: RANDOM FOREST FEATURE IMPORTANCE
    # ==========================================

    print("\n========== RANDOM FOREST FEATURE IMPORTANCE ==========")

    rf_model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        oob_score=True,
        n_jobs=-1
    )

    rf_model.fit(X_train_processed, y_train)

    print("Random Forest OOB Score:",
          round(rf_model.oob_score_, 4))

    # Get impurity-based feature importance
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": rf_model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    top_10_features = importance_df.head(10).copy()

    print("\nTop 10 Random Forest Features:")

    print(top_10_features.round(6).to_string(index=False))

    # ==========================================
    # PART C: PERMUTATION IMPORTANCE
    # ==========================================

    print("\n========== PERMUTATION IMPORTANCE ==========")

    permutation_result = permutation_importance(
        rf_model,
        X_test_processed,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=42,
        n_jobs=-1
    )

    permutation_df = pd.DataFrame({
        "Feature": feature_names,
        "Permutation Importance": permutation_result.importances_mean
    })

    # Keep the same ten features identified by impurity importance
    top_10_permutation = top_10_features[
        ["Feature"]
    ].merge(
        permutation_df,
        on="Feature",
        how="left"
    )

    top_10_permutation = top_10_permutation.sort_values(
        by="Permutation Importance",
        ascending=False
    )

    print("\nPermutation Importance for the Same Top 10 Features:")

    print(top_10_permutation.round(6).to_string(index=False))

    print("\n========== ANALYSIS COMPLETED ==========")

    return {
        "l1_zero_count": l1_zero_count,
        "l2_zero_count": l2_zero_count,
        "l1_removed_features": l1_removed_features,
        "oob_score": rf_model.oob_score_,
        "top_10_features": top_10_features,
        "permutation_importance": top_10_permutation
    }


def analyze_fairness():

    print("\n========== FAIRNESS ANALYSIS ==========")

    # Step 1: Load tuned champion and test data
    training_results = train_tuned_models()

    champion_model = training_results["champion_model"]
    X_test = training_results["X_test"]
    y_test = training_results["y_test"]

    # Step 2: Predict refund probabilities
    y_prob = champion_model.predict_proba(X_test)[:, 1]

    # Step 3: Apply selected risk threshold
    RISK_THRESHOLD = 0.20

    y_pred = (y_prob >= RISK_THRESHOLD).astype(int)

    # Step 4: Identify city groups using one-hot encoded columns
    fairness_df = pd.DataFrame(index=X_test.index)

    fairness_df["actual"] = y_test
    fairness_df["predicted"] = y_pred

    fairness_df["city_group"] = np.where(
        X_test["city_tier_Metro"] == 1,
        "Metro",
        "Tier-2"
    )

    # Step 5: Calculate metrics for each city group
    results = []

    for city in ["Metro", "Tier-2"]:

        group = fairness_df[fairness_df["city_group"] == city]

        actual = group["actual"]
        predicted = group["predicted"]

        sample_size = len(group)
        actual_refunds = int(actual.sum())
        predicted_high_risk = int(predicted.sum())

        true_positive = int(
            ((actual == 1) & (predicted == 1)).sum()
        )

        recall = (
            true_positive / actual_refunds
            if actual_refunds > 0 else 0
        )

        precision = (
            true_positive / predicted_high_risk
            if predicted_high_risk > 0 else 0
        )

        risk_share = (
            predicted_high_risk / sample_size
            if sample_size > 0 else 0
        )

        results.append({
            "City Group": city,
            "Sample Size": sample_size,
            "Actual Refunds": actual_refunds,
            "Predicted High Risk": predicted_high_risk,
            "Risk Share": risk_share,
            "Recall": recall,
            "Precision": precision
        })

    # Step 6: Display fairness metrics
    results_df = pd.DataFrame(results)

    print("\nFairness Metrics by City Group:")

    print(results_df.round(4).to_string(index=False))

    # Step 7: Calculate absolute differences
    metro = results_df[
        results_df["City Group"] == "Metro"
    ].iloc[0]

    tier2 = results_df[
        results_df["City Group"] == "Tier-2"
    ].iloc[0]

    print("\n========== ABSOLUTE GROUP DIFFERENCES ==========")

    for metric in ["Risk Share", "Recall", "Precision"]:

        gap = abs(metro[metric] - tier2[metric])

        print(f"{metric} Gap: {gap:.4f}")

    print("\nFairness analysis completed.")

    return results_df


def save_model_versions():

    print("\n========== MODEL VERSIONING ==========")

    # Step 1: Create models directory
    os.makedirs("models", exist_ok=True)

    # ==========================================
    # MODEL V1 - BASELINE LOGISTIC REGRESSION
    # ==========================================

    print("\nTraining baseline Logistic Regression...")

    baseline_model = train_logistic_regression()

    joblib.dump(
        baseline_model,
        "models/model_v1.pkl"
    )

    print("\nModel V1 saved successfully:")
    print("models/model_v1.pkl")

    # ==========================================
    # MODEL V2 - TUNED CHAMPION MODEL
    # ==========================================

    print("\nTraining tuned champion model...")

    training_results = train_tuned_models()

    champion_model = training_results["champion_model"]

    champion_name = training_results["champion_name"]

    joblib.dump(
        champion_model,
        "models/model_v2.pkl"
    )

    print("\nModel V2 saved successfully:")
    print("models/model_v2.pkl")

    print("\nChampion Model:", champion_name)

    # Step 3: Verify saved files
    print("\n========== SAVED MODEL FILES ==========")

    for model_file in ["model_v1.pkl", "model_v2.pkl"]:

        model_path = os.path.join("models", model_file)

        if os.path.exists(model_path):

            print(f"{model_file}: Saved successfully")

        else:

            print(f"{model_file}: File not found")

    print("\nModel versioning completed.")

    return {
        "model_v1": baseline_model,
        "model_v2": champion_model,
        "champion_name": champion_name
    }


if __name__ == "__main__":
    save_model_versions()