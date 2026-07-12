import pandas as pd
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from pickle import dump, load
from dotenv import load_dotenv

load_dotenv()

MODEL_N_ESTIMATORS = int(os.getenv('MODEL_N_ESTIMATORS', 100))
MODEL_MAX_DEPTH = int(os.getenv('MODEL_MAX_DEPTH', 10))
MODEL_RANDOM_STATE = int(os.getenv('MODEL_RANDOM_STATE', 42))


def split_data(df: pd.DataFrame):
    y = df['Survived']
    X = df[["Pclass", "Sex", "Age", "SibSp", "Parch", "Embarked"]]
    return X, y


def open_data(path="data/titanic_dataset_train.csv"):
    try:
        df = pd.read_csv(path)
        df = df[['Survived', "Pclass", "Sex", "Age", "SibSp", "Parch", "Embarked"]]
        return df
    except FileNotFoundError:
        print(f"❌ Файл {path} не найден!")
        return None
    except Exception as e:
        print(f"❌ Ошибка при загрузке данных: {e}")
        return None


def preprocess_data(df: pd.DataFrame, test=True):
    if df is None:
        return None, None if test else None

    df = df.dropna()

    if test:
        X_df, y_df = split_data(df)
    else:
        X_df = df.copy()
        y_df = None

    to_encode = ['Sex', 'Embarked']
    for col in to_encode:
        if col in X_df.columns:
            dummy = pd.get_dummies(X_df[col], prefix=col)
            X_df = pd.concat([X_df, dummy], axis=1)
            X_df.drop(col, axis=1, inplace=True)

    if test:
        return X_df, y_df
    else:
        return X_df


def train_model(X_df, y_df, path="data/model_weights.mw"):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    model = RandomForestClassifier(
        n_estimators=MODEL_N_ESTIMATORS,
        random_state=MODEL_RANDOM_STATE,
        max_depth=MODEL_MAX_DEPTH
    )
    model.fit(X_df, y_df)

    test_prediction = model.predict(X_df)
    accuracy = accuracy_score(test_prediction, y_df)
    print(f"✅ Model accuracy: {accuracy:.2%}")

    with open(path, "wb") as file:
        dump(model, file)

    print(f"✅ Model saved to {path}")
    return accuracy


def load_model(path="data/model_weights.mw"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"❌ Модель не найдена по пути: {path}")

    with open(path, "rb") as file:
        model = load(file)
    return model


def predict(model, df):
    prediction = model.predict(df)[0]
    prediction_proba = model.predict_proba(df)[0]
    return prediction, prediction_proba


def fit_and_save_model_from_file(data_path="data/titanic_dataset_train.csv",
                                 model_path="data/model_weights.mw"):
    try:
        df = open_data(data_path)
        if df is None:
            return None

        X_df, y_df = preprocess_data(df)
        if X_df is None:
            return None

        accuracy = train_model(X_df, y_df, model_path)
        return accuracy
    except Exception as e:
        print(f"❌ Ошибка при обучении модели: {e}")
        return None


if __name__ == "__main__":
    print("🔄 Обучение модели...")
    accuracy = fit_and_save_model_from_file()
    if accuracy:
        print(f"✅ Модель успешно обучена с точностью {accuracy:.2%}")
    else:
        print("❌ Ошибка при обучении модели")