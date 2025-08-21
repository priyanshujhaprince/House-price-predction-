# src/train_model.py
"""
Train a Ridge Regression model (closed form / normal equation) with a simple lambda search,
save model parameters and normalization metadata to model/.

Put your CSV in data/ folder (any name *.csv). Expected: target column named 'Price'
OR the first column will be treated as target. Features will be auto-detected (preferred list used if present).
All numeric inputs will be rounded to integers.

Run:
    python src/train_model.py
Outputs (in model/):
 - ridge_theta.npy        (numpy array of parameters, shape = n_features+1)
 - normalization.pkl      (joblib dict with mean/std/features/target/lambda/train_min/train_max)
"""
import os, glob, joblib, json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def find_csv():
    files = glob.glob(os.path.join("data","*.csv"))
    if not files:
        raise FileNotFoundError("No CSV found in data/ folder. Put your dataset there.")
    return files[0]

def normal_equation(X, Y, lam):
    lam_m = lam * np.eye(X.shape[1])
    lam_m[0,0] = 0.0
    return np.linalg.inv(X.T @ X + lam_m) @ X.T @ Y

def rel_error(pred, actual, eps=1e-8):
    return np.mean(np.abs((actual - pred) / (actual + eps)))

def main():
    csv_path = find_csv()
    print("Loading:", csv_path)
    df = pd.read_csv(csv_path)
    # ---- rename common columns to user's preferred names if present ----
    rename_map = {
        "LotArea":"SquareFoot",
        "OverallQual":"OverAll",
        "YearRemodAdd":"RegistryDate",
        "TotalBsmtSF":"BasementArea",
        "GrLivArea":"LivingArea",
        "FullBath":"Bathroom",
        "HalfBath":"Wahroom",
        "KitchenAbvGr":"Kitchen",
        "SalePrice":"Price",
        "saleprice":"Price",
        "price":"Price"
    }
    df = df.rename(columns={k:v for k,v in rename_map.items() if k in df.columns})
    # If Price not present, assume first column is target
    if "Price" not in df.columns:
        cols = df.columns.tolist()
        df = df.copy()
        df.rename(columns={cols[0]: "Price"}, inplace=True)
        print(f"No explicit 'Price' column found — using first column '{cols[0]}' as target and renaming to 'Price'.")

    # Preferred feature order (will use those that exist)
    preferred = ["SquareFoot","OverAll","RegistryDate","BasementArea","LivingArea",
                 "Bathroom","Wahroom","Kitchen","GarageCars","GarageArea"]
    features = [c for c in preferred if c in df.columns]
    if not features:
        # fallback: take all except Price
        features = [c for c in df.columns if c != "Price"]
    print("Features used:", features)

    # Keep only target + features (and force integer values)
    cols_keep = ["Price"] + features
    df = df[cols_keep].copy()
    # Round and convert to int (user wanted no decimals)
    df = df.round(0).astype(int)

    # Save train min/max for mapping to 1-10 crore later
    train_min = int(df["Price"].min())
    train_max = int(df["Price"].max())
    print(f"Train Price range: min={train_min}, max={train_max}")

    # Compute mean/std for normalizing (ddof=0 to match earlier behavior)
    mean_s = df.mean()
    std_s = df.std(ddof=0).replace(0,1.0)

    # Normalize dataframe (column-wise)
    df_norm = (df - mean_s) / std_s

    arr = df_norm.values
    Y = arr[:,0].reshape(-1,1)
    X = arr[:,1:]
    X = np.concatenate([np.ones((X.shape[0],1)), X], axis=1)

    # Train/validation split for lambda search
    X_train, X_val, Y_train, Y_val = train_test_split(X, Y, test_size=0.10, random_state=42)

    # Search lambda (0..200 step 5)
    best_lam = None
    best_err = float('inf')
    for lam in range(0, 201, 5):
        th = normal_equation(X_train, Y_train, lam)
        pred = X_val @ th
        err = rel_error(pred, Y_val)
        if err < best_err:
            best_err = err
            best_lam = lam
    print(f"Best lambda: {best_lam} (val rel error={best_err:.4f})")

    # Train final theta on full data
    theta = normal_equation(X, Y, best_lam).flatten()

    # Save artifacts
    os.makedirs("model", exist_ok=True)
    np.save(os.path.join("model","ridge_theta.npy"), theta)
    meta = {
        "features": features,
        "mean": mean_s[["Price"] + features].to_dict(),
        "std": std_s[["Price"] + features].to_dict(),
        "target": "Price",
        "lambda": int(best_lam),
        "train_min": int(train_min),
        "train_max": int(train_max)
    }
    joblib.dump(meta, os.path.join("model","normalization.pkl"))
    with open(os.path.join("model","normalization.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("Saved: model/ridge_theta.npy and model/normalization.pkl")
    print("Done.")

if __name__ == "__main__":
    main()
