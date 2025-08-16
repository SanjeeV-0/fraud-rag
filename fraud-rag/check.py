def score_transactions(df):
    print("Columns in input df:", df.columns.tolist())
    model = lgb.Booster(model_file="models/tabular/fraud_lgb.txt")
    
    # Make sure only existing columns are used
    existing_features = [f for f in FEATURES if f in df.columns]
    if len(existing_features) != len(FEATURES):
        missing = set(FEATURES) - set(existing_features)
        raise ValueError(f"Missing columns for scoring: {missing}")
    
    X = df[existing_features]
    
    # Convert categorical features
    for col in CATEGORICAL_FEATURES:
        if col in X.columns:
            X[col] = X[col].astype("category")
    
    return model.predict(X)
