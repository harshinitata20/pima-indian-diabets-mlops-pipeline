import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle
import yaml
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from mlflow.models import infer_signature
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from urllib.parse import urlparse
import mlflow

os.environ['MLFLOW_TRACKING_URI'] = 'https://dagshub.com/harshinitata05/machinelearningpipeline.mlflow'
os.environ['MLFLOW_TRACKING_USERNAME'] = 'harshinitata05'
os.environ['MLFLOW_TRACKING_PASSWORD'] = '0bb091b92e3ce99100be8311d440ec68a47cd6b9'

def hyperparametr_tuning(X_train, y_train,param_grid):
    rf=RandomForestClassifier()
    grid_search=GridSearchCV(estimator=rf, param_grid=param_grid,cv=3,n_jobs=-1,verbose=2)
    grid_search.fit(X_train, y_train)
    return grid_search

print("Loading parameters...")
params=yaml.safe_load(open("params.yaml"))["train"]
print(f"Parameters: {params}")

def train(data_path, model_path, random_state,n_estimators, max_depth):
    print(f"Starting training with data from {data_path}")
    data=pd.read_csv(data_path, header=None)
    print(f"Data loaded: {data.shape}")
    X=data.iloc[:, :-1]
    y=data.iloc[:, -1]

    mlflow_uri = urlparse(os.environ['MLFLOW_TRACKING_URI']).netloc

    with mlflow.start_run():
        X_train, X_test, y_train, y_test=train_test_split(X, y, test_size=0.20)
        signature=infer_signature(X_train, y_train)

        param_grid = {
            'n_estimators': [100,200],
            'max_depth': [5,10,None],
            'min_samples_split': [2,5],
            'min_samples_leaf': [1,2]
        }
        grid_search = hyperparametr_tuning(X_train, y_train, param_grid)

        best_model = grid_search.best_estimator_

        y_pred=best_model.predict(X_test)
        acc_score=accuracy_score(y_test, y_pred)
        print(f"Accuracy Score: {acc_score}")

        mlflow.log_metric("accuracy_score", acc_score)
        mlflow.log_param("best_n_estimators",grid_search.best_params_['n_estimators'])
        mlflow.log_param("best_max_depth",grid_search.best_params_['max_depth'])
        mlflow.log_param("best_min_samples_split",grid_search.best_params_['min_samples_split'])
        mlflow.log_param("best_min_samples_leaf",grid_search.best_params_['min_samples_leaf'])

        cm=confusion_matrix(y_test, y_pred)
        cr=classification_report(y_test, y_pred)
        print(f"Confusion Matrix:\n{cm}")
        print(f"Classification Report:\n{cr}")

        mlflow.log_text(str(cm), "confusion_matrix.txt")
        mlflow.log_text(cr, "classification_report.txt")

        # Log model using compatible method for DagsHub
        try:
            mlflow.sklearn.log_model(best_model, "model", signature=signature)
        except Exception as e:
            print(f"Warning: Could not log model to MLflow: {e}")
            print("Model will still be saved locally")

        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        with open(model_path, "wb") as f:
            pickle.dump(best_model, f)

        print(f"Model trained and saved at {model_path}")

if __name__=="__main__":
    train(
        data_path=params["input"],
        model_path=params["model"],
        random_state=params["random_state"],
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"]
    )