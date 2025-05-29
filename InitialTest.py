import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import warnings
from plantcv import plantcv as pcv 
from plantcv.parallel import WorkflowInputs
from pixellib.instance import instance_segmentation
from ImageProcessor import ImageProcessor
from morphologicalFuncs import morphologicalFuncs
import pandas as pd
import time

Folder = "1"
SubFolder = "1"
# Path = "data/SOI/" + Folder  +"/"+SubFolder+ "/JPG/"
Path = "data/SOI/" + Folder  + "/JPG/"
all_files = [os.path.join(Path, f) for f in os.listdir(Path) if os.path.isfile(os.path.join(Path, f))] 
# df_feature_set = pd.DataFrame(columns=['ImageName', 'area', 'perimeter', 'width', 'height', 'longest_path', 'convex_hull_area', 'ellipse_major', 'ellipse_minor', 'eccentricity', 'solidity', 'aspect_ratio', 'normalized_area', 'computed_solidity', 'circularity', 'path_density', 'ellipse_ratio', 'ellipse_eccentricity', 'tip_count', 'normalized_tip_count', 'normalized_tip_count2', 'branch_pts', 'normalized_branch_pts', 'normalized_branch_pts2', 'segment_path_length_mean', 'segment_path_length_normalized', 'segment_path_length_normalized1', 'segment_path_length_normalized2', 'avg_segment_area_norm', 'segment_area_norm_normalized', 'segment_area_norm_normalized1', 'segment_area_norm_normalized2', 'exception'
# ])
# df_feature_set = pd.read_csv(Path+ Folder +"_"+SubFolder+ ".csv")
df_feature_set = pd.read_csv(Path + "output.csv")
# --- CONFIGURATION ---
plt.ioff()
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# folder_path = "data/"
# image_path = os.path.join(folder_path, "IMG_5347.JPG")
model_path = "data/pixeltest/mask_rcnn_coco.h5"



def find_largest_roi_index(rois):
    """
    Finds the index of the ROI with the largest area.

    Parameters:
        rois (np.ndarray): An Nx4 array of ROIs in the format [ymin, xmin, ymax, xmax].

    Returns:
        int: Index of the ROI with the largest area.
    """
    if not isinstance(rois, np.ndarray):
        rois = np.array(rois)

    # Calculate heights and widths
    heights = rois[:, 2] - rois[:, 0]
    widths = rois[:, 3] - rois[:, 1]

    # Compute areas
    areas = heights * widths

    # Return index of the largest area
    return int(np.argmax(areas))


# --- HELPER FUNCTION ---
def keep_largest_component(bw_image):
    
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw_image, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(bw_image)
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == largest_label).astype(np.uint8) * 255

# --- SEGMENTATION SETUP ---
segment_image = instance_segmentation()
segment_image.load_model(model_path)
target_classes = segment_image.select_target_classes(potted_plant=True)
i=1
all_file_count = str(len(all_files)-len(df_feature_set)) 

for image_path in all_files:
    
    if df_feature_set['ImageName'][df_feature_set['ImageName'].eq(image_path)].any():
        continue
    start_time = time.time()
    print(str(i) + " out of " + all_file_count)
    i+=1
    # --- WORKFLOW INPUT SETUP ---
    args = WorkflowInputs(
        images=[image_path],
        names="image1",
        result="side_view_morphology_analysis.json",
        outdir=".",
        writeimg=True,
        debug="plot"
    )
    pcv.params.debug = args.debug
    pcv.params.sample_label = "plant"
    pcv.params.dpi = 1000
    
    # --- READ IMAGE ---
    # img, _, _ = pcv.readimage(filename=args.image1)
    try:
        img = ImageProcessor.read_image_correct_orientation(args.image1)
    except Exception as e:
        new_row = {'ImageName': image_path, 'exception': str(e)}
        continue
        
        
    original_img = img.copy()
    
    # --- SHOW ORIGINAL IMAGE ---
    plt.imshow(img)
    plt.axis('off')
    plt.show()
    
    try:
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
        
        roi_index = find_largest_roi_index(segmask['rois'])
        # --- ROI EXTRACTION ---
        roi_coords = segmask["rois"][roi_index]
        y1, x1, y2, x2 = roi_coords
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
        binary_mask = cv2.dilate(binary_mask, kernel, iterations=1)
        # black_img = black_img * binary_mask
        
        # --- MORPHOLOGICAL FEATURE EXTRACTION ---
        new_row = morphologicalFuncs.extract_morphological_features(
            black_img, roi1, img, original_img,image_path 
        )
        end_time = time.time()
        
        new_row['runtime_sec']=end_time-start_time
        
    except Exception as e:
        new_row = {'ImageName': image_path, 'exception': str(e)}
      
    df_feature_set.loc[len(df_feature_set)] = new_row 
    df_feature_set.to_csv(Path+"output.csv", index=False)
      
  
   