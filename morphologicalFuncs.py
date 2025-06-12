from plantcv import plantcv as pcv
import numpy as np
import cv2
import math

def remove_small_components(bw_image):
    bw_image = (bw_image > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw_image, connectivity=8)
    output = np.zeros_like(bw_image)

    if num_labels <= 1:
        return output  # Only background present

    areas = stats[1:, cv2.CC_STAT_AREA]  # Skip background
    max_area = np.max(areas)
    threshold = 0.1 * max_area

    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= threshold:
            output[labels == i] = 255

    return output

class morphologicalFuncs:
    
    def extract_morphological_features(b_thresh, roi1, img, original_img, name):
        kept_mask = pcv.roi.filter(mask=b_thresh, roi=roi1, roi_type='partial')
        kept_mask = remove_small_components(kept_mask)

        img_height, img_width = img.shape[:2]
        cropped_mask = kept_mask[0:img_height, 0:img_width]
        cropped_img = img

        # Skeletonize and prune
        skeleton = pcv.morphology.skeletonize(mask=cropped_mask)
        pruned_skel, seg_img, edge_objects = pcv.morphology.prune(skel_img=skeleton, size=150, mask=cropped_mask)

        for size in [100, 50, 25, 2]:
            pruned_skel, seg_img, edge_objects = pcv.morphology.prune(skel_img=pruned_skel, size=size, mask=cropped_mask)

        # Segment sorting and analysis
        leaf_obj, stem_obj = pcv.morphology.segment_sort(skel_img=pruned_skel, objects=edge_objects, mask=cropped_mask)
        pcv.morphology.fill_segments(mask=cropped_mask, objects=leaf_obj, label="default")
        pcv.morphology.find_branch_pts(skel_img=pruned_skel, mask=cropped_mask, label="default")
        pcv.morphology.find_tips(skel_img=pruned_skel, mask=None, label="default")

        # Set parameters for drawing (if needed later)
        pcv.params.text_size = 5
        pcv.params.text_thickness = 7
        pcv.params.line_thickness = 10

        segmented_img, labeled_img = pcv.morphology.segment_id(skel_img=pruned_skel, objects=leaf_obj, mask=cropped_mask)
        pcv.morphology.segment_path_length(segmented_img=segmented_img, objects=leaf_obj, label="default")
        pcv.analyze.size(img=cropped_img, labeled_mask=cropped_mask, label="default")

        
        obs1 = pcv.outputs.observations['default_1']

        features = {
            'ImageName': name,
            'area': obs1['area']['value'],  
            'width': obs1['width']['value'],
            'height': obs1['height']['value'],         
            'convex_hull_area': obs1['convex_hull_area']['value'],           
            'exception': ''
        }

        return features



    def extract_morphological_fullfeatures(b_thresh, roi1, img, original_img, name):
        kept_mask = pcv.roi.filter(mask=b_thresh, roi=roi1, roi_type='partial')
        kept_mask = remove_small_components(kept_mask)

        img_height, img_width = img.shape[:2]
        cropped_mask = kept_mask[0:img_height, 0:img_width]
        cropped_img = img

        # Skeletonize and prune
        skeleton = pcv.morphology.skeletonize(mask=cropped_mask)
        pruned_skel, seg_img, edge_objects = pcv.morphology.prune(skel_img=skeleton, size=150, mask=cropped_mask)

        for size in [100, 50, 25, 2]:
            pruned_skel, seg_img, edge_objects = pcv.morphology.prune(skel_img=pruned_skel, size=size, mask=cropped_mask)

        # Segment sorting and analysis
        leaf_obj, stem_obj = pcv.morphology.segment_sort(skel_img=pruned_skel, objects=edge_objects, mask=cropped_mask)
        pcv.morphology.fill_segments(mask=cropped_mask, objects=leaf_obj, label="default")
        pcv.morphology.find_branch_pts(skel_img=pruned_skel, mask=cropped_mask, label="default")
        pcv.morphology.find_tips(skel_img=pruned_skel, mask=None, label="default")

        # Set parameters for drawing (if needed later)
        pcv.params.text_size = 5
        pcv.params.text_thickness = 7
        pcv.params.line_thickness = 10

        segmented_img, labeled_img = pcv.morphology.segment_id(skel_img=pruned_skel, objects=leaf_obj, mask=cropped_mask)
        pcv.morphology.segment_path_length(segmented_img=segmented_img, objects=leaf_obj, label="default")
        pcv.analyze.size(img=cropped_img, labeled_mask=cropped_mask, label="default")

        obs = pcv.outputs.observations['default']
        obs1 = pcv.outputs.observations['default_1']

        features = {
            'ImageName': name,
            'area': obs1['area']['value'],
            'perimeter': obs1['perimeter']['value'],
            'width': obs1['width']['value'],
            'height': obs1['height']['value'],
            'longest_path': obs1['longest_path']['value'],
            'convex_hull_area': obs1['convex_hull_area']['value'],
            'ellipse_major': obs1['ellipse_major_axis']['value'],
            'ellipse_minor': obs1['ellipse_minor_axis']['value'],
            'eccentricity': obs1['ellipse_eccentricity']['value'],
            'solidity': obs1['solidity']['value'],
            'aspect_ratio': obs1['width']['value'] / obs1['height']['value'],
            'normalized_area': obs1['area']['value'] / (obs1['width']['value'] * obs1['height']['value']),
            'computed_solidity': obs1['area']['value'] / obs1['convex_hull_area']['value'],
            'circularity': (4 * math.pi * obs1['area']['value']) / (obs1['perimeter']['value'] ** 2),
            'path_density': obs1['longest_path']['value'] / obs1['height']['value'],
            'ellipse_ratio': obs1['ellipse_major_axis']['value'] / obs1['ellipse_minor_axis']['value'],
            'ellipse_eccentricity': obs1['ellipse_eccentricity']['value'],
            'tip_count': len(obs['tips']['value']),
            'normalized_tip_count': len(obs['tips']['value']) / obs1['area']['value'],
            'normalized_tip_count2': len(obs['tips']['value']) / obs1['longest_path']['value'],
            'branch_pts': len(obs['branch_pts']['value']),
            'normalized_branch_pts': len(obs['branch_pts']['value']) / obs1['area']['value'],
            'normalized_branch_pts2': len(obs['branch_pts']['value']) / obs1['longest_path']['value'],
            'segment_path_length_mean': np.mean(obs['segment_path_length']['value']),
            'segment_path_length_normalized': np.mean(obs['segment_path_length']['value']) / obs1['longest_path']['value'],
            'segment_path_length_normalized1': np.mean(obs['segment_path_length']['value']) / obs1['height']['value'],
            'segment_path_length_normalized2': np.mean(obs['segment_path_length']['value']) / math.sqrt(obs1['area']['value']),
            'avg_segment_area_norm': np.mean(obs['segment_area']['value']),
            'segment_area_norm_normalized': np.mean(obs['segment_area']['value']) / obs1['area']['value'],
            'segment_area_norm_normalized1': np.mean(obs['segment_area']['value']) / obs1['height']['value'],
            'segment_area_norm_normalized2': np.mean(obs['segment_area']['value']) / obs1['longest_path']['value'],
            'exception': ''
        }

        return features
