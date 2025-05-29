import pandas as pd
import pickle
import matplotlib.pyplot as plt


path = "data/RF/"
# Loading the stored best estimator found after hyperparameters tuning performed through GridSearchCV
file = open(path + "RF_tuned.model", "rb") # open the file in reading mood
rf_tuned = pickle.load(file) # load information from the file
file.close() # close the file
# Load the saved model
with open(path + "RF_tuned.model", "rb") as f:
    model = pickle.load(f)

# Load and prepare the data
df = pd.read_csv('data/data_cleaned.csv')
df = df.sample(frac=1).reset_index(drop=True)
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# Loading training set indices to recover the splits used during fitting
file = open(path + "train_idx_rf.split", "rb") # open the file in reading mood
train_idx = pickle.load(file) # load information from the file
file.close() # close the file

# Loading validation set indices to recover the splits used during fitting
file = open(path + "val_idx_rf.split", "rb") # open the file in reading mood
val_idx = pickle.load(file) # load information from the file
file.close() # close the file

# Recovering the split corresponding to the best fold based on validation RMSE
X_train = X.iloc[train_idx[2]]
y_train = y.iloc[train_idx[2]]
X_val = X.iloc[val_idx[2]]
y_val = y.iloc[val_idx[2]]

# Fitting the estimator on the training set
best_rf = rf_tuned.fit(X_train,y_train)
# Getting the features importance from the built-in method of the Random Forest regressor in scikit
print("Importance of the features used to train the Random Forest regressor are:\n",best_rf.feature_importances_)


# Visualizing features sorted by importance 
sorted_idx = best_rf.feature_importances_.argsort()
plt.barh(X.columns[sorted_idx], best_rf.feature_importances_[sorted_idx])
plt.xlabel("Random Forest Feature Importance")