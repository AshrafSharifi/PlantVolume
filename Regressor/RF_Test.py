import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.ensemble import RandomForestRegressor

path = "data/RF/"
# Loading the stored best estimator found after hyperparameters tuning performed through GridSearchCV
file = open(path + "RF_tuned.model", "rb") # open the file in reading mood
rf_tuned = pickle.load(file) # load information from the file
file.close() # close the file


rf_gs = pd.read_csv(path +"RF_gs_results.csv")
# Extracting performance results for the best estimator obtained
params = rf_tuned.get_params()
n_estimators = params.get("n_estimators")
max_depth = params.get("max_depth")
min_samples_split = params.get("min_samples_split")
min_samples_leaf = params.get("min_samples_leaf")
max_features = params.get("max_features")
# Matching 
results = rf_gs[(rf_gs["param_n_estimators"]==n_estimators) & (rf_gs["param_max_depth"]==max_depth) & (rf_gs["param_min_samples_split"]==min_samples_split) & (rf_gs["param_min_samples_leaf"]==min_samples_leaf) & (rf_gs["param_max_features"]==max_features)]
results = results[["split0_test_score","split1_test_score","split2_test_score","split3_test_score","split4_test_score",
                   "split0_train_score","split1_train_score","split2_train_score","split3_train_score","split4_train_score"]]

rf_gs = pd.read_csv(path +"RF_gs_results.csv")

# Calculating RMSE from MSE stored in the results of cross-validated grid searcch
print("RMSE of every fold:\n",results**0.5,"\n")
print("The cross-validated RMSE is: ",np.median(results**0.5))


# # Extract training and test (validation) MSE
train_scores = results[[f"split{i}_train_score" for i in range(5)]].values.flatten()
test_scores = results[[f"split{i}_test_score" for i in range(5)]].values.flatten()

# # Convert MSE to RMSE
train_rmse = np.sqrt(train_scores)
test_rmse = np.sqrt(test_scores)

# # Print and compare
print("Training RMSE for each fold:", train_rmse)
print("Validation RMSE for each fold:", test_rmse)
print("\nAverage Training RMSE:", np.mean(train_rmse))
print("Average Validation RMSE:", np.mean(test_rmse))





