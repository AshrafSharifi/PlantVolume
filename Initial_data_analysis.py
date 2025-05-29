import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

Files = ["1_1","1_2","1_3","2_1","2_2","2_3","4","5"]
ground_truth = pd.read_excel('data/GroundTruth/Pheno_measures_only harvested.xlsx')
df = pd.DataFrame()

df_rows = []
for instance in Files:

    df_temp = pd.DataFrame()
    Path = "data/CSV_Features/" + instance + ".csv"
    feature_file = pd.read_csv(Path)
    features_set = []
    feature_file = feature_file[feature_file['exception'].isnull()]
    feature_file = feature_file.dropna(subset=feature_file.columns[:-1]).reset_index(drop=True)
    print(len(feature_file))
    
    
    
    
    
    dict_normalize_map = dict()
    dict_normalize_map[0] = {'area','normalized_area'}
    dict_normalize_map[1] = {'width','height','longest_path','aspect_ratio','path_density'}
    dict_normalize_map[2] = {'convex_hull_area','solidity'}
    dict_normalize_map[3] = {'ellipse_major','ellipse_minor','ellipse_ratio'}
    dict_normalize_map[4] = {'tip_count','normalized_tip_count','normalized_tip_count2'}
    dict_normalize_map[5] = {'branch_pts','normalized_branch_pts','normalized_branch_pts2'}
    dict_normalize_map[6] = {'segment_path_length_mean','segment_path_length_normalized','segment_path_length_normalized1','segment_path_length_normalized2'}
    dict_normalize_map[7] = {'avg_segment_area_norm','segment_area_norm_normalized','segment_area_norm_normalized1','segment_area_norm_normalized2'}
    dict_normalize_map[8] = {'circularity','eccentricity','ellipse_eccentricity'}
    
    
    ground_truth_volum = ground_truth[ground_truth['folder_map']==instance+'_']['Voxel Volume Total mmÂ³']
    ground_truth_volum_mean = np.mean(ground_truth_volum[:-1])
    print(instance)
    print(ground_truth_volum_mean)
    
    for key, features in dict_normalize_map.items():
        
        features = list(features)
        num_feats = len(features)
        
        # Dynamically set rows and columns for subplots
        cols = 3
        rows = (num_feats + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 4))
        axes = axes.flatten()
    
        for i, feature in enumerate(features):
            features_set.append(feature)
            data = feature_file[feature]
            x_data = list(range(len(data)))
            y_data = list(data)
            mean_val = np.mean(y_data)
            std_val = np.std(y_data)
    
            axes[i].scatter(x_data, y_data, color='blue', alpha=0.7)
            axes[i].set_title(f'{feature}\nmean: {mean_val:.2f}, std: {std_val:.2f}')
            axes[i].set_xlabel('Sample Index')
            axes[i].set_ylabel('Value')
    
        # Turn off any unused subplots
        for j in range(num_feats, len(axes)):
            axes[j].axis('off')
    
        plt.tight_layout()
        plt.subplots_adjust(top=0.9)
        plt.show()

    
    df_temp = feature_file[features_set].copy()
    df_temp['volume'] = ground_truth_volum_mean
    df_temp['volume']= ground_truth_volum_mean
    df_rows.append(df_temp)
    # after the loop
    df = pd.concat(df_rows, ignore_index=True)


df.to_csv("data/allData.csv", index=False)
correMtr = df.corr()['volume'].drop('volume')  # drop self-correlation
plt.figure(figsize=(10, 6))
sns.barplot(x=correMtr.values, y=correMtr.index, palette='coolwarm',hue =correMtr.index,legend=False)
plt.xlabel('Correlation with Volume')
plt.title('Feature Correlation with Volume')
plt.tight_layout()
plt.show()
