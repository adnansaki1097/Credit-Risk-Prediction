import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from preprocess import preprocess_data


def main():
    # 1. Load dataset
    df = pd.read_csv("data/Loan.csv")

    # 2. Preprocess data
    TARGET_COL = "LoanApproved"

    X, y, preprocessor = preprocess_data(
        df,
        target_col=TARGET_COL,
        return_preprocessor=True
    )

    # 3. Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 4. Train model
    model = LogisticRegression(
        max_iter=3000,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # 5. Evaluate model
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Model Accuracy: {accuracy:.4f}")

    # 6. Save model and preprocessor
    joblib.dump(model, "model/credit_model.pkl")
    joblib.dump(preprocessor, "model/preprocessor.pkl")

    print("Saved: model/credit_model.pkl")
    print("Saved: model/preprocessor.pkl")


if __name__ == "__main__":
    main()
