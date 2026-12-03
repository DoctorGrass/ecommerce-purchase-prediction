# -*- coding: utf-8 -*-
"""Пайплайн обучения модели прогнозирования вероятности покупки.

Запуск из корня проекта:
    python src/train.py

Пайплайн: загрузка данных -> очистка -> feature engineering ->
стратифицированное разбиение 80/20 -> обучение CatBoost ->
5-fold кросс-валидация -> метрики на holdout.
"""
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
DATA_PATH = "data/online_shoppers_intention.csv"
CAT_COLS = ["Month", "VisitorType", "OperatingSystems", "Browser", "Region", "TrafficType"]


def load_and_prepare(path: str) -> pd.DataFrame:
    """Загрузка данных, удаление дубликатов, генерация признаков."""
    df = pd.read_csv(path)

    # Полные дубликаты сессий искажают оценку качества — убираем
    df = df.drop_duplicates().reset_index(drop=True)

    # Логарифмируем скошенные длительности
    for col in ["Administrative_Duration", "Informational_Duration", "ProductRelated_Duration"]:
        df[col + "_log"] = np.log1p(df[col])

    # Агрегированные признаки сессии
    df["TotalPages"] = df["Administrative"] + df["Informational"] + df["ProductRelated"]
    df["TotalDuration"] = (df["Administrative_Duration"]
                           + df["Informational_Duration"]
                           + df["ProductRelated_Duration"])
    df["ProductTimeShare"] = (
        df["ProductRelated_Duration"] / df["TotalDuration"].replace(0, np.nan)
    ).fillna(0)

    # Категориальные признаки приводим к строкам для CatBoost
    df[CAT_COLS] = df[CAT_COLS].astype(str)
    df["Weekend"] = df["Weekend"].astype(int)
    return df


def build_model() -> CatBoostClassifier:
    """Конфигурация CatBoost: балансировка классов + ранний останов."""
    return CatBoostClassifier(
        iterations=800,
        learning_rate=0.05,
        depth=6,
        loss_function="Logloss",
        auto_class_weights="Balanced",
        random_seed=RANDOM_STATE,
        early_stopping_rounds=80,
        verbose=0,
    )


def main() -> None:
    df = load_and_prepare(DATA_PATH)
    y = df["Revenue"].astype(int)
    X = df.drop(columns=["Revenue"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]} | "
          f"доля покупок: {y_test.mean():.1%}")

    # 5-fold кросс-валидация — устойчивость оценки
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    auc_scores = []
    for tr_idx, val_idx in skf.split(X, y):
        model = build_model()
        model.fit(X.iloc[tr_idx], y.iloc[tr_idx], cat_features=CAT_COLS)
        auc_scores.append(roc_auc_score(
            y.iloc[val_idx], model.predict_proba(X.iloc[val_idx])[:, 1]))
    print(f"CV ROC-AUC: {np.mean(auc_scores):.4f} ± {np.std(auc_scores):.4f}")

    # Финальная модель на train, оценка на holdout
    model = build_model()
    model.fit(X_train, y_train, cat_features=CAT_COLS,
              eval_set=(X_test, y_test))
    proba = model.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)

    print(f"Holdout ROC-AUC: {roc_auc_score(y_test, proba):.4f}")
    print(f"Holdout PR-AUC:  {average_precision_score(y_test, proba):.4f}")
    print(f"F1 / P / R:      {f1_score(y_test, pred):.3f} / "
          f"{precision_score(y_test, pred):.3f} / {recall_score(y_test, pred):.3f}")

    top = pd.Series(model.get_feature_importance(),
                    index=model.feature_names_).sort_values(ascending=False)
    print("\nТоп-5 признаков:")
    print(top.head(5).round(1).to_string())


if __name__ == "__main__":
    main()
