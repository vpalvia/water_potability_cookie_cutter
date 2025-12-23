import pandas as pd
import numpy as np
import os
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score
import pickle
import json

test_data = pd.read_csv("./data/processed/test_processed.csv")

X_test = test_data.iloc[:,0:-1].values
y_test = test_data.iloc[:,-1].values

model = pickle.load(open("models/model.pkl","rb"))

y_pred = model.predict(X_test)

acc= accuracy_score(y_test,y_pred)
pre= precision_score(y_test,y_pred)
recall=recall_score(y_test,y_pred)
f1=recall_score(y_test,y_pred)

metrics_dict = {
        'acc':acc,
        'pre':pre,
        'recall':recall,
        'f1':f1
}

with open('reports/metrics.json','w') as file:
    json.dump(metrics_dict,file,indent=4)
