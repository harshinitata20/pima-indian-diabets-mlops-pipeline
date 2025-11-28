import pandas as pd
import pickle
from sklearn.metrics import accuracy_score
import yaml
import os
import mlflow
from urllib.parse import urlparse

os.environ['MLFLOW_TRACKING_URI'] = 'https://dagshub.com/harshinitata05/machinelearningpipeline.mlflow'
os.environ['MLFLOW_TRACKING_USERNAME'] = 'harshinitata05'
os.environ['MLFLOW_TRACKING_PASSWORD'] = '0bb091b92e3ce99100be8311d440ec68a47cd6b9'

params=yaml.safe_load(open("params.yaml"))["evaluate"]

def evaluate(model_path, data_path):
    data=pd.read_csv(data_path, header=None)
    X=data.iloc[:, :-1]
    y=data.iloc[:, -1]

    mlflow.set_tracking_uri(os.environ['MLFLOW_TRACKING_URI'])
    
    model=pickle.load(open(model_path, "rb"))

    predictions=model.predict(X)
    acc=accuracy_score(y, predictions)

    mlflow.log_metric("evaluation_accuracy", acc)
    print(f"Evaluation Accuracy: {acc}")

if __name__=="__main__":
    evaluate(
        model_path=params["model_path"],
        data_path=params["data_path"]
    )