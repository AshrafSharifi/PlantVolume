import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn import metrics
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv('data/data_cleaned.csv')
df = df.sample(frac=1).reset_index(drop=True)
X= df.iloc[:,:-1]
y= df.iloc[:,-1]
# Initialize variables
kf = KFold(n_splits=6, shuffle=True, random_state=42)
scaler = StandardScaler()
lin_reg = LinearRegression()
validation = []


# Perform cross-validation
for train_idx, val_idx in kf.split(X, y):
    # Define training and validation sets
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        
    # Standardize features
    X_train_std = scaler.fit_transform(X_train)
    X_val_std = scaler.transform(X_val)  # Correctly use transform on validation data
    
    # Fit model and predict
    lin_reg.fit(X_train_std, y_train)
    y_pred = lin_reg.predict(X_val_std)
        
    # Store results
    tmp = {"y_val": y_val, "y_pred": y_pred}
    tmp_df = pd.DataFrame(tmp)
    validation.append(tmp_df)   

# Calculate R-squared for each fold
all_r2 = np.zeros(kf.get_n_splits())
for i, fold in enumerate(validation):
    y_val = fold['y_val'].to_numpy()
    y_pred = fold['y_pred'].to_numpy()
    all_r2[i] = metrics.r2_score(y_val, y_pred)

# Calculate the adjusted R-squared
n = len(y)  # number of observations
p = X.shape[1]  # number of features
adjusted_r2 = 1 - (1 - np.mean(all_r2)) * (n - 1) / (n - p - 1)

# Calculate RMSE for each fold
all_rmse = np.zeros(kf.get_n_splits())
for i, fold in enumerate(validation):
    y_val = fold['y_val'].to_numpy()
    y_pred = fold['y_pred'].to_numpy()
    mse = metrics.mean_squared_error(y_val, y_pred)
    all_rmse[i] = np.sqrt(mse)

# Calculate the cross-validated RMSE
cross_validated_rmse = np.mean(all_rmse)

# Print results
print("R-squared of each fold:", all_r2)
print("Average R-squared:", np.mean(all_r2))
print("Standard Deviation of R-squared:", np.std(all_r2))
print("The cross-validated R-squared is:", np.mean(all_r2))
print("The adjusted R-squared is:", adjusted_r2)
print("RMSE of each fold:", all_rmse)
print("The cross-validated RMSE is:", cross_validated_rmse)



# # Visualizing real versus predicted "mbi_ex"
# fig, axs = plt.subplots(ncols=3,nrows=2,figsize=(13,10))
# sns.set_style("white")
# axs = axs.flatten()
# index = 0
# for i in np.arange(6):
#     pred = validation[i]
#     pred = pred.to_numpy()        
#     sns.regplot(y=pred[:,1], x=pred[:,0], ax=axs[index])
#     title = "CV "+str(i)
#     axs[index].set_title(title)
#     axs[index].set_xlabel("Real mbi_ex")
#     axs[index].set_ylabel("Predicted mbi_ex")
#     index = index + 1 
# plt.tight_layout(pad=0.4, w_pad=0.5, h_pad=5.0)