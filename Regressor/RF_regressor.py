import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.ensemble import RandomForestRegressor

path = "data/RF/"
df = pd.read_csv('data/data_cleaned.csv')
df = df.sample(frac=1).reset_index(drop=True)
X= df.iloc[:,:-1]
y= df.iloc[:,-1]

## Defining hyperparameters' range for tuning through GridSearchCV
param_grid = {"n_estimators":[50 ,100,300], # number of trees in the forest
              "max_depth":[4, 5,10], # maximum depth of the tree
              "min_samples_split":[5,10,20], # minimum number of samples required to split an internal node
              "min_samples_leaf":[10,20], # minimum number of samples required to be at a leaf node
              "max_features":[3,8,13,29]} # number of features to consider (3 is log2(#features) and 13 is the whole number of features)
#
## Defining the GridSearchCV object that will consider the best estimator based on MSE (the random forest criterion used)
# grid = GridSearchCV(RandomForestRegressor(random_state=42),param_grid,cv=KFold(n_splits=5),verbose=4)

grid = GridSearchCV(
    estimator=RandomForestRegressor(random_state=42),
    param_grid=param_grid,
    cv=KFold(n_splits=5),
    verbose=4,
    return_train_score=True
)
#
## Storing indices to recover the splits
train_idx = []
val_idx = []
for train,val in grid.cv.split(X,y):
    train_idx.append(train)
    val_idx.append(val)
#
## Fitting the model for hyperparameters grid search
grid.fit(X,y)
#
## Storing results
#
file = open(path+ "RF_tuned.model", "wb") # open a file in writing mood
pickle.dump(grid.best_estimator_, file) # dump information to that file
file.close() # close the file 
#
file = open(path+ "train_idx_rf.split", "wb") # open a file in writing mood
pickle.dump(train_idx, file) # dump information to that file
file.close() # close the file 
#
file = open(path+ "val_idx_rf.split", "wb") # open a file in writing mood
pickle.dump(val_idx, file) # dump information to that file
file.close() # close the file 
#
pd.DataFrame(grid.cv_results_).to_csv(path+ "RF_gs_results.csv") # save the grid search in a csv
# Loading the stored best estimator found aft