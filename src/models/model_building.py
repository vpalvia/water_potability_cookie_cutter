import pandas as pd
import numpy as np
import os
from sklearn.ensemble import RandomForestClassifier
import pickle
import yaml


train_data = pd.read_csv("./data/processed/train_processed.csv")

with open("params.yaml", "r") as f:
    params = yaml.safe_load(f)

test_size = params["model_building"]["n_estimators"]

#X_train = train_data.iloc[:,0:-1].values
#y_train = train_data.iloc[:,-1].values

X_train = train_data.drop(columns=['Potability'],axis=1)
y_train = train_data['Potability']

clf = RandomForestClassifier()
clf.fit(X_train,y_train)

pickle.dump(clf,open("models/model.pkl","wb"))



