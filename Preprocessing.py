import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


data = pd.read_csv("data/allData.csv")
features = ['normalized_area','aspect_ratio','path_density','convex_hull_area','solidity','ellipse_ratio',
            'normalized_tip_count','normalized_tip_count2','normalized_branch_pts','normalized_branch_pts2',
            'segment_path_length_normalized','segment_path_length_normalized1','segment_path_length_normalized2',
            'segment_area_norm_normalized','segment_area_norm_normalized1','segment_area_norm_normalized2',
            'circularity','eccentricity','ellipse_eccentricity']


target = 'volume'

data_groupd= data.groupby(target)
cleaned_groups = []
for _,group in data_groupd:
    

    # Boxplot to visualize outliers
    plt.figure(figsize=(16, 12))
    
    # Generate boxplots for each numeric column
    for i, column in enumerate(features, 1):
        plt.subplot(5, 4, i)
        sns.boxplot(data=group[column])
        plt.title(column)
    
    # Adjust layout
    plt.tight_layout()
    plt.show()
    
    df_outlier_percentage = pd.DataFrame(columns=['col','per'])
    # Calculate outliers percentage in every column
    for column in features:
        content = group[column]
        q1 = content.quantile(0.25)
        q3 = content.quantile(0.75)
        irq = q3 - q1 # interquartile range
        content_col = content[(content <= q1 - 1.5 * irq) | (content >= q3 + 1.5 * irq)] # whiskers represent the expected data variation and they extend 1.5 * irq from box upper and lower bounds
        perc = np.shape(content_col)[0] * 100.0 / np.shape(data)[0]
        # print("Column %s outliers = %.2f%%" % (column, perc))
        df_outlier_percentage.loc[len(df_outlier_percentage)] = {'col':column,'per':perc}
    
    df_outlier_percentage = df_outlier_percentage.sort_values(by='per',ascending=False) 
    
    # Columns with high outlier percentages
    high_outlier_columns = df_outlier_percentage[0:5]['col']
    
    # Remove outliers from each high outlier column
    for column in high_outlier_columns:
        print(column)
        content = group[column]
        Q1 = content.quantile(0.25)
        Q3 = content.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        group = group[(content >= lower_bound) & (content <= upper_bound)]
        
 
    
    cleaned_groups.append(group)
data_cleaned = pd.concat(cleaned_groups, ignore_index=True)
data_cleaned = pd.DataFrame(data_cleaned)
data_cleaned.to_csv('data/data_cleaned.csv',index=False)
features = features.append(target)
correMtr = data_cleaned[features].corr()
mask = np.array(correMtr)
mask[np.tril_indices_from(mask)] = False # the correlation matrix is symmetric
# Heat map for correlation matrix
fig,ax = plt.subplots(figsize=(8,8))
sns.set_style("white")
sns.heatmap(correMtr,mask=mask,vmin=-1.0,vmax=1.0,square=True,annot=True,fmt="0.2f",ax=ax)
ax.set_title('Correlation matrix of attributes')
plt.show()


correMtr = data_cleaned.corr()['volume'].drop('volume')  # Drop self-correlation

plt.figure(figsize=(8, 6))
sns.barplot(x=correMtr.values, y=correMtr.index, hue=correMtr.index,legend=False,  palette='coolwarm')
plt.title('Correlation with Volume')
plt.xlabel('Correlation Coefficient')
plt.tight_layout()
plt.show()
 