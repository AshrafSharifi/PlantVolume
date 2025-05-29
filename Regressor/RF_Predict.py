import pickle
import pandas as pd
import matplotlib.pyplot as plt


path = "data/RF/"
# Load the saved model
with open(path + "RF_tuned.model", "rb") as f:
    model = pickle.load(f)

file = open(path+ "train_idx_rf.split", "rb") # open the file in reading mood
train_idx_rf = pickle.load(file) # load information from the file
file.close() # close the file

file = open(path+ "val_idx_rf.split", "rb") # open the file in reading mood
val_idx_rf = pickle.load(file) # load information from the file
file.close() # close the file


# Load and prepare the data
df = pd.read_csv('data/data_cleaned.csv')
df = df.sample(frac=1).reset_index(drop=True)
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

x_val = X.iloc[val_idx_rf[0],:]
y_val = y.iloc[val_idx_rf[0]]
# Predict using the model
predictions = model.predict(x_val)

