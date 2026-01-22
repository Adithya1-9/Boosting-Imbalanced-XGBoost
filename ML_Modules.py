import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve
from sklearn.feature_extraction.text import TfidfVectorizer

from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt


def preprocess_data(input_df):

    input_df = input_df[['v1', 'v2']]
    input_df.columns = ['label', 'message']

    encoder = LabelEncoder()
    input_df['label'] = encoder.fit_transform(input_df['label'])

    X = input_df['message']
    y = input_df['label']

    return X, y


def handle_imbalance(X, y):

    vectorizer = TfidfVectorizer(stop_words='english', max_features=3000)
    X_vec = vectorizer.fit_transform(X)

    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_vec, y)

    return X_res, y_res


def train_xgboost(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=5,
        eval_metric='logloss'
    )

    model.fit(X_train, y_train)

    return model, X_test, y_test


def evaluate_model(model, X_test, y_test):

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    roc = roc_auc_score(y_test, y_prob)
    print("ROC-AUC Score:", roc)

    precision, recall, _ = precision_recall_curve(y_test, y_prob)

    print("\nPrecision-Recall curve generated.")

    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    plt.show()











        