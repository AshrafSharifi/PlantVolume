import pandas as pd
import numpy as np
import json
import os
import cv2
import matplotlib.pyplot as plt
import warnings
from plantcv import plantcv as pcv 
from plantcv.parallel import WorkflowInputs
from pixellib.instance import instance_segmentation
from ImageProcessor import ImageProcessor
from utility import utility
from morphologicalFuncs import morphologicalFuncs
import time

Folder = "5"
SubFolder = "1"
actual_pot_height_mm = 85
actual_pot_diameter_mm = 85
Path = "data/CrossSectionInfo/"
# ----------------------------pixellib
plt.ioff()
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
model_path = "data/pixeltest/mask_rcnn_coco.h5"
segment_image = instance_segmentation()
segment_image.load_model(model_path)
target_classes = segment_image.select_target_classes(potted_plant=True)
# ----------------------------end of pixellib

ground_truth_columns = ['Convex Hull Area mmÂ²', 'Plant Height Averaged mm',
                        'Plant Height Max mm', 'Voxel Volume Total mmÂ³','Digital Biomass mmÂ³']


with open('data/SFT_imageInfoes.json', 'r') as f:
    SFT_data = json.load(f)
    
front_view_image = SFT_data[Folder][SubFolder]['Front']
side_view_image = SFT_data[Folder][SubFolder]['Side']
top_view_image = SFT_data[Folder][SubFolder]['Top']


df_groundTruth = pd.read_excel('data/GroundTruth/Pheno_measures_only harvested.xlsx')
if Folder in ("1","2","3"):
    df_groundTruth = df_groundTruth[df_groundTruth['folder_map']==Folder+'_'+SubFolder+'_'].iloc[:-1,:-1]
    img_Path = f"data/SOI/{Folder}/{SubFolder}/JPG/"
else:
    df_groundTruth = df_groundTruth[df_groundTruth['folder_map']==Folder+'_'].iloc[:-1,:-1]
    img_Path = f"data/SOI/{Folder}/JPG/"

df_groundTruth = df_groundTruth[ground_truth_columns]
df_computations_mm = pd.DataFrame(columns=['ImageName','View', 'pot_height_px', 'roi_width_px','roi_height_px',
                                       'width_px', 'width_mm','height_px', 'height_mm',
                                       'area_px','area_mm2','convex_hull_area_px','convex_hull_area_mm2',
                                       'scaling_factor_mm_per_px','exception'])

# Start timers
start_wall = time.perf_counter()      
start_cpu = time.process_time()

for position, filename in SFT_data[Folder][SubFolder].items():
    
    image_path = f"{img_Path}{filename}"
    new_row = {'ImageName': image_path,'view':position, 'exception': None}
    
    # --- WORKFLOW INPUT SETUP ---
    args = WorkflowInputs(
        images=[image_path],
        names="image1",
        result="side_view_morphology_analysis.json",
        outdir=".",
        writeimg=False,
        debug= None
    )
    # pcv.params.debug = "plot" if args.debug else None
    # pcv.params.debug = args.debug
    pcv.params.sample_label = "plant"
    pcv.params.dpi = 1000
    


    img = ImageProcessor.read_image_correct_orientation(args.image1)

    colorspace_img = pcv.visualize.colorspaces(rgb_img=img)    
        
    original_img = img.copy()
    
    # --- SHOW ORIGINAL IMAGE ---
    plt.imshow(img)
    plt.axis('off')
    plt.show()
    
    
    try:
 
        
        if position in ['Front','Side']:
            
            # --- PLANT SEGMENTATION ---
            segmask, output = segment_image.segmentImage(
                image_path, 
                segment_target_classes=target_classes, 
                extract_segmented_objects=True,
                show_bboxes=True, 
                save_extracted_objects=False,
                text_size=2, 
                text_thickness=7,
                box_thickness=6
            )
        

            plt.imshow(output)
            plt.axis("off")
            plt.show()
            roi_index = utility.find_largest_roi_index(segmask['rois'])
            # --- ROI EXTRACTION ---
            roi_coords = segmask["rois"][roi_index]
            y1, x1, y2, x2 = roi_coords
            height_px = y2 - y1  # vertical span
            width_px = x2 - x1   # horizontal span
        


        
            x1 = max(0, x1 - 70)  # avoid going out of bounds
            x2 = x2 + 70
            roi = img[y1:y2, x1:x2]
            extracted_object = segmask["extracted_objects"][roi_index]
            
            _, _, binary_mask = ImageProcessor.align_object_to_center_of_roi_and_image(img, roi_coords, extracted_object)
            
            # --- IMAGE PREPROCESSING ---
            for _ in range(4):
                img = cv2.bilateralFilter(img, 9, 75, 75)
            
            a_channel = pcv.rgb2gray_lab(rgb_img=img, channel="a")
            inverted_a = pcv.invert(a_channel)
            
            # --- MORPHOLOGICAL SMOOTHING ---
            kernel = np.ones((5, 5), np.uint8)
            inverted_a = cv2.morphologyEx(inverted_a, cv2.MORPH_CLOSE, kernel)
            plt.imshow(inverted_a)
            plt.axis('off')
            plt.show()
            
            # --- THRESHOLDING ---
            b_thresh = pcv.threshold.binary(gray_img=inverted_a, threshold=131, object_type='light')
            plt.imshow(b_thresh)
            plt.show()
            
           
            
            # --- CENTER OF MASS VISUALIZATION ---
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            
            plt.figure()
            plt.imshow(b_thresh, cmap='gray')
            plt.scatter(center_x, center_y, c='red', s=100, label="Center of Mass")
            plt.title("Binary Threshold Mask with Center of Mass")
            plt.legend()
            plt.axis('off')
            plt.show()
            
            # --- ROI CREATION AND CLEANING ---
            roi_h, roi_w = y2 - y1, x2 - x1
            roi1 = pcv.roi.rectangle(img=b_thresh, x=x1, y=y1, h=roi_h, w=roi_w)
            
            black_img = np.zeros_like(b_thresh)
            black_img[y1:y2, x1:x2] = b_thresh[y1:y2, x1:x2]
            
            plt.imshow(black_img, cmap='gray')
            plt.axis("off")
            plt.title("ROI with Outside Black")
            plt.show()
            
            # --- FINAL MASK CLEANUP ---
            kernel = np.ones((10, 10), np.uint8)
            binary_mask = cv2.dilate(binary_mask, kernel, iterations=1)
            # black_img = black_img * binary_mask
            
            # --- MORPHOLOGICAL FEATURE EXTRACTION ---
            features = morphologicalFuncs.extract_morphological_features(
                black_img, roi1, img, original_img,image_path 
            )
       
        
            
            roi_height_px = y2 - y1  # vertical span
            roi_width_px = x2 - x1   # horizontal span
            
            plant_height_px = features['height']
            plant_width_px = features['width']
            observed_pot_height_px = roi_height_px - plant_height_px
            
            scaling_factor_mm_per_px = actual_pot_height_mm / observed_pot_height_px
            
            new_row.update({
                'View':position,
                'pot_height_px': observed_pot_height_px,
                'roi_width_px': roi_width_px,
                'roi_height_px': roi_height_px,
                'width_px': features['width'],
                'width_mm': features['width']*scaling_factor_mm_per_px,
                'height_px': features['height'],
                'height_mm': features['height'] * scaling_factor_mm_per_px,
                'area_px':features['area'],
                'area_mm2': features['area'] * (scaling_factor_mm_per_px ** 2),
                'convex_hull_area_px':features['convex_hull_area'] ,
                'convex_hull_area_mm2': features['convex_hull_area'] * ( scaling_factor_mm_per_px** 2),
                'scaling_factor_mm_per_px':scaling_factor_mm_per_px,  
                'runtime_sec': 0
            })
            
        else:
            a_channel = pcv.rgb2gray_lab(rgb_img=img, channel="a")
            inverted_a = pcv.invert(a_channel)

            # --- MORPHOLOGICAL SMOOTHING ---
            kernel = np.ones((5, 5), np.uint8)
            inverted_a = cv2.morphologyEx(inverted_a, cv2.MORPH_CLOSE, kernel)
            plt.imshow(inverted_a)
            plt.axis('off')
            plt.show()

            # --- THRESHOLDING ---
            b_thresh = pcv.threshold.binary(gray_img=inverted_a, threshold=131, object_type='light')
            plt.imshow(b_thresh)
            plt.show()

            y1, x1, y2, x2 = utility.get_roi_from_binary_image(b_thresh)
            pot_diameter_px = utility.calculate_Pot_diameter(img, [y1, x1, y2, x2])

            height_px = y2 - y1  # vertical span
            width_px = x2 - x1   # horizontal span

            

            x1 = x1  # avoid going out of bounds
            
            x2 = x2 
            roi = img[y1:y2, x1:x2]



            # --- INTERSECTION WITH SEGMENTED MASK ---
            # b_thresh = cv2.bitwise_and(b_thresh, binary_mask)
            # plt.imshow(b_thresh)
            # plt.show()

            # b_thresh = keep_largest_component(b_thresh)
            # plt.imshow(b_thresh)
            # plt.show()

            # --- CENTER OF MASS VISUALIZATION ---
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            plt.figure()
            plt.imshow(b_thresh, cmap='gray')
            plt.scatter(center_x, center_y, c='red', s=100, label="Center of Mass")
            plt.title("Binary Threshold Mask with Center of Mass")
            plt.legend()
            plt.axis('off')
            plt.show()

            # --- ROI CREATION AND CLEANING ---
            roi_h, roi_w = y2 - y1, x2 - x1
            roi1 = pcv.roi.rectangle(img=b_thresh, x=x1, y=y1, h=roi_h, w=roi_w)

            black_img = np.zeros_like(b_thresh)
            black_img[y1:y2, x1:x2] = b_thresh[y1:y2, x1:x2]

            plt.imshow(black_img, cmap='gray')
            plt.axis("off")
            plt.title("ROI with Outside Black")
            plt.show()

            # --- FINAL MASK CLEANUP ---
            kernel = np.ones((10, 10), np.uint8)
            binary_mask = cv2.dilate(b_thresh, kernel, iterations=1)
            # black_img = black_img * binary_mask

            # --- MORPHOLOGICAL FEATURE EXTRACTION ---
            features = morphologicalFuncs.extract_morphological_features(
                black_img, roi1, img, img,image_path
            )

            scaling_factor_mm_per_px = actual_pot_diameter_mm / pot_diameter_px 
            
            new_row= {
                'View':position,
                'pot_height_px': 0,
                'roi_width_px': roi_w,
                'roi_height_px': roi_h,
                'width_px': features['width'],
                'width_mm': features['width']*scaling_factor_mm_per_px,
                'height_px': features['height'],
                'height_mm': features['height'] * scaling_factor_mm_per_px,
                'area_px':features['area'],
                'area_mm2': features['area'] * (scaling_factor_mm_per_px ** 2),
                'convex_hull_area_px':features['convex_hull_area'] ,
                'convex_hull_area_mm2': features['convex_hull_area'] * ( scaling_factor_mm_per_px** 2),
                'scaling_factor_mm_per_px':scaling_factor_mm_per_px,
                'runtime_sec': 0,
                 'ImageName': image_path, 
                 'exception': ''
            }

    except Exception as e:
        new_row = {'ImageName': image_path, 'exception': str(e)}
    finally:
        df_computations_mm.loc[len(df_computations_mm)] = new_row 
    
# End timers
end_wall = time.perf_counter()
end_cpu = time.process_time()
print(f"Wall-clock time: {end_wall - start_wall:.4f} seconds")
print(f"CPU time: {end_cpu - start_cpu:.4f} seconds")
df_computations_mm.to_csv(Path+Folder + "_"+SubFolder+ ".csv", index=False)
      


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
