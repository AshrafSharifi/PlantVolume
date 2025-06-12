import pandas as pd
import numpy as np
import json


Folder = "1"
SubFolder = "3"




df_groundTruth = pd.read_excel('data/GroundTruth/Pheno_measures_only harvested.xlsx')
if Folder in ("1","2"):
    df_groundTruth = df_groundTruth[df_groundTruth['folder_map']==Folder+'_'+SubFolder+'_'].iloc[:-1,:-1]
else:
    df_groundTruth = df_groundTruth[df_groundTruth['folder_map']==Folder+'_'].iloc[:-1,:-1]
    
df_groundTruth = df_groundTruth[['Convex Hull Area mmÂ²', 'Plant Height Averaged mm',
                                 'Plant Height Max mm', 'Voxel Volume Total mmÂ³','Digital Biomass mmÂ³']]

print('---Ground Truth---')
print(np.mean(df_groundTruth,0))
print('------------------')

df_computation_mm = pd.read_csv(f"data/CrossSectionInfo/{Folder}_{SubFolder}.csv")
front_row = df_computation_mm[df_computation_mm['View']=='Front'].reset_index(drop=True)
side_row = df_computation_mm[df_computation_mm['View']=='Side'].reset_index(drop=True)
top_row = df_computation_mm[df_computation_mm['View']=='Top'].reset_index(drop=True)

topArea_mm = top_row['area_mm2'][0]
front_height_mm = front_row['height_mm'][0]
side_height_mm = side_row['height_mm'][0]
mean_height = (front_height_mm+side_height_mm) * 0.5

print('convex_hull_area_mm2: {:.1f}'.format(top_row['convex_hull_area_mm2'][0]))    

print("Front height (Max): {:.1f}, Front height (90%) {:.1f}".format(front_height_mm, front_height_mm * 0.9))

print("Side height (Max): {:.1f}, Side height (90%) {:.1f}".format(side_height_mm, side_height_mm * 0.9))

print("Mean height: {:.1f}".format(mean_height))




print("Digital biomass mm3:(Mean height) {:.1f}".format(round(topArea_mm*mean_height, -3)))
print("Digital biomass mm3:(Front height) {:.1f}".format(round(topArea_mm*front_height_mm, -3)))
print("Digital biomass mm3:(Side height) {:.1f}".format(round(topArea_mm*side_height_mm, -3)))







