import pandas as pd
import sys
import os
import ML_Modules as mm

def main():

    filename = input("Enter dataset filename: ").strip()
    file_path = os.path.join(sys.path[0], filename)

    try:
        df = pd.read_csv(file_path, encoding='latin-1')
    except FileNotFoundError:
        print(f"Error: File '{filename}' not found.")
        sys.exit(1)

    print("\nDataset loaded successfully.\n")

    print("Preview of dataset:")
    print(df.head())
    print()

    print("Dataset information:")
    df.info()
    print()

    X, y = mm.preprocess_data(df)

    print("\nHandling class imbalance using SMOTE...")
    X_res, y_res = mm.handle_imbalance(X, y)

    print("\nTraining XGBoost model...")
    model, X_test, y_test = mm.train_xgboost(X_res, y_res)

    print("\nEvaluating model performance...")
    mm.evaluate_model(model, X_test, y_test)

if __name__ == "__main__":
    main()
