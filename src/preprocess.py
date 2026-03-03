import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def preprocess_data(df, target_col=None, return_preprocessor=False):
    """
    Preprocess Loan.csv dataset

    - Drops unwanted columns
    - Imputes missing values
    - One-hot encodes categorical features
    - Scales numerical features
    """

    df = df.copy()

    # 1. Drop unnecessary columns
    drop_cols = ["ApplicationDate", "Unnamed: 0"]
    for col in drop_cols:
        if col in df.columns:
            df.drop(col, axis=1, inplace=True)

    # 2. Separate target
    y = None
    if target_col and target_col in df.columns:
        y = df[target_col]
        X = df.drop(target_col, axis=1)
    else:
        X = df

    # 3. Column types
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    # 4. Pipelines
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False   # ✅ FIXED
            )),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ]
    )

    # 5. Fit & transform
    X_processed = preprocessor.fit_transform(X)

    # 6. Feature names
    feature_names = []
    if numeric_cols:
        feature_names.extend(numeric_cols)
    if categorical_cols:
        ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
        feature_names.extend(
            ohe.get_feature_names_out(categorical_cols)
        )

    X_df = pd.DataFrame(X_processed, columns=feature_names, index=X.index)

    if y is not None:
        if return_preprocessor:
            return X_df, y, preprocessor
        return X_df, y

    if return_preprocessor:
        return X_df, preprocessor
    return X_df
