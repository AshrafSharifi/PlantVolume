import cv2
import numpy as np
import matplotlib.pyplot as plt
# from skimage.exposure import match_histograms
from skimage.color import rgb2gray
from skimage.filters import threshold_otsu
from skimage.morphology import binary_closing, binary_opening, disk, remove_small_objects, remove_small_holes, thin
from PIL import Image, ExifTags
import numpy as np
import cv2

class ImageProcessor:
    
    def align_object_to_center_of_roi_and_image(img, roi_coordinates, extracted_object):
        # Extract roi coordinates
        y1_new, x1, y2_new, x2 = roi_coordinates
    
        # Create a black image with the same size as the original image
        black_img = np.zeros_like(img)
    
        # Get image size
        img_h, img_w = img.shape[:2]
    
        # Get the center of the original image
        img_center_y = img_h // 2
        img_center_x = img_w // 2
    
        # Extract the object (e.g., from segmask)
        extracted_object = np.array(extracted_object, dtype=np.uint8)
        gray_img = cv2.cvtColor(extracted_object, cv2.COLOR_BGR2GRAY)
        extracted_object_h, extracted_object_w = gray_img.shape[:2]
    
        # Get the center of the extracted object
        object_center_y = extracted_object_h // 2
        object_center_x = extracted_object_w // 2
    
        # Calculate the top-left corner for placing the extracted object in the center of the black image
        new_y1 = img_center_y - object_center_y
        new_x1 = img_center_x - object_center_x
    
        # Place the extracted object at the new calculated position
        black_img[new_y1:new_y1 + extracted_object_h, new_x1:new_x1 + extracted_object_w] = extracted_object
    
        # Now align the center of the extracted object to the center of the ROI
        # Calculate the center of the ROI (from the ROI coordinates)
        roi_center_y = (y1_new + y2_new) // 2
        roi_center_x = (x1 + x2) // 2
    
        # Calculate the shift needed to align the object center to the ROI center
        shift_y = roi_center_y - object_center_y
        shift_x = roi_center_x - object_center_x
    
        # Create a final image with the object aligned to the ROI center
        aligned_img = np.zeros_like(img)  # Start with a black image
        aligned_img[shift_y:shift_y + extracted_object_h, shift_x:shift_x + extracted_object_w] = extracted_object
    
        # Compute the new aligned ROI coordinates
        new_roi_y1 = shift_y
        new_roi_x1 = shift_x
        new_roi_y2 = new_roi_y1 + extracted_object_h
        new_roi_x2 = new_roi_x1 + extracted_object_w
    
        aligned_roi_coordinates = (new_roi_y1, new_roi_x1, new_roi_y2, new_roi_x2)
        gray_img = cv2.cvtColor(aligned_img, cv2.COLOR_BGR2GRAY)
     
        binary_mask = (gray_img > 0).astype(np.uint8)
        return aligned_img, aligned_roi_coordinates,binary_mask
    
    def center_roi(img, roi_coordinates):
        """
        Centers the extracted ROI in the image frame.
        
        Parameters:
            img (numpy array): Original image.
            roi_coordinates (tuple): (y1, x1, y2, x2) - ROI bounding box.
            
        Returns:
            img_centered (numpy array): Image with ROI centered.
        """
        # Extract ROI coordinates
        y1, x1, y2, x2 = roi_coordinates
    
        # Extract ROI from image
        roi = img[y1:y2, x1:x2].copy()
    
        # Get image dimensions
        img_h, img_w, _ = img.shape
        roi_h, roi_w, _ = roi.shape
    
        # Calculate center position in the image
        new_x1 = (img_w - roi_w) // 2
        new_y1 = (img_h - roi_h) // 2
        new_x2 = new_x1 + roi_w
        new_y2 = new_y1 + roi_h
    
        # Create a blank image with same size as original
        img_centered = np.zeros_like(img)
    
        # Place ROI at the new centered position
        img_centered[new_y1:new_y2, new_x1:new_x2] = roi
    
        return img_centered

    
    def ignore_pot(roi):
        y1, x1, y2, x2 = roi
        # Compute width and height
        # roi_w = x2 - x1  # Width of the ROI
        roi_h = y2 - y1  # Height of the ROI
        
        # Define the amount to shift upward (adjust this based on the pot size)
        shift_pixels = min(50,int(roi_h * 0.3))  # Move up by 30% of ROI height (adjust as needed)
        
        # Compute new y1 (shift upward)
        y2_new = y2 - shift_pixels -50  # Ensure it doesn't go below 0
        
        # Adjust height to avoid exceeding the image boundaries
        roi_h = y2 - y1
        
        # Adjust height to maintain ROI size
        y1_new = max(0,y2_new - roi_h)  # Keep the same height after shifting
        
        return x1,x2,y1_new,y2_new
    
    # def apply_roi(img,roi):
        
    #     y1, x1, y2, x2 = roi
    #     mask = np.zeros(img.shape[:2], dtype=np.uint8)

    #     mask[y1:y2, x1:x2] = 255

    #     ignore_color = (128, 128, 128)

    #     img[mask == 0] = ignore_color

    #     return img
    
    

    def apply_roi(img, roi):
        """
        Extracts the ROI from the image and centers it within the same image frame.
        
        Parameters:
            img (numpy array): Original image.
            roi (tuple): (y1, x1, y2, x2) - ROI bounding box.
            
        Returns:
            img_centered (numpy array): Image with ROI centered.
            new_roi (tuple): Updated (y1, x1, y2, x2) coordinates of the centered ROI.
        """
        y1, x1, y2, x2 = roi
        
        # Extract ROI
        roi_img = img[y1:y2, x1:x2].copy()
    
        # Get image and ROI dimensions
        img_h, img_w = img.shape[:2]
        roi_h, roi_w = roi_img.shape[:2]
    
        # Compute new centered position
        new_x1 = (img_w - roi_w) // 2
        new_y1 = (img_h - roi_h) // 2
        new_x2 = new_x1 + roi_w
        new_y2 = new_y1 + roi_h
    
        # Create a blank image filled with ignore color (gray background)
        img_centered = np.full_like(img, (128, 128, 128))  # Ignore color (gray)
    
        # Place the ROI in the center
        img_centered[new_y1:new_y2, new_x1:new_x2] = roi_img
    
        # Return updated ROI coordinates
        new_roi = (new_y1, new_x1, new_y2, new_x2)
    
        return img_centered, new_roi

    
    def skeleton_extraction(img,display=True):
        img_gray = rgb2gray(img)  # Convert segmented mask to grayscale

        # Step 3: Thresholding to obtain binary mask
        mask = img_gray < threshold_otsu(img_gray) + 15/255
        mask = binary_opening(binary_closing(mask, disk(2)), disk(2))  # Noise reduction
        mask = remove_small_objects(mask, 300)
        mask = remove_small_holes(mask, 300)

        # Step 4: Apply skeletonization
        skeleton = thin(mask)
        
        if display:
            # Step 5: Overlay the skeleton on the segmented object
            overlay = img.copy()
            overlay[skeleton] = [0, 255, 255]  # Color the skeleton in red
    
            # Display the results
            fig, ax = plt.subplots(1, 3, figsize=(15, 5))
            ax[0].imshow(skeleton)
            ax[0].set_title("Original Image")
            ax[1].imshow(img, cmap='gray')
            ax[1].set_title("Segmented Object")
            ax[2].imshow(overlay, cmap='gray')
            ax[2].set_title("Overlay Object")
    
            plt.show()
        return skeleton
        
        
    def remove_noises(bw_img):
        kernel = np.ones((3,3), np.uint8)
    
        # Apply morphological opening (erosion followed by dilation)
        bw_img = cv2.morphologyEx(bw_img, cv2.MORPH_OPEN, kernel)
        
        
        # Perform connected component analysis
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bw_img, connectivity=8)
        
        # Initialize a mask to store the largest component
        largest_component = np.zeros_like(bw_img)
        
        # Find the label of the largest component (excluding the background)
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])  # Skip background (label 0)
        
        # Create a mask for the largest component
        largest_component[labels == largest_label] = 255
        
        return largest_component
    
    
    def color_transfer(source, target):
        for i in range(3):  # For each channel (R, G, B)
            source_mean, source_std = source[:, :, i].mean(), source[:, :, i].std()
            target_mean, target_std = target[:, :, i].mean(), target[:, :, i].std()

            source[:, :, i] = (source[:, :, i] - source_mean) * (target_std / source_std) + target_mean
        
        return np.clip(source, 0, 255).astype(np.uint8)
    def color_match(source, reference):
        
        matched = source.copy()
        for channel in range(3):  # Iterate over R, G, B channels
            src_mean, src_std = source[:, :, channel].mean(), source[:, :, channel].std()
            ref_mean, ref_std = reference[:, :, channel].mean(), reference[:, :, channel].std()

            # Apply the transformation
            matched[:, :, channel] = ((source[:, :, channel] - src_mean) / src_std) * ref_std + ref_mean
        output = np.clip(matched, 0, 255).astype(np.uint8)
        
        # matched = match_histograms(source, reference,  channel_axis=-1)

        # Save or display the result
        output = cv2.cvtColor(matched, cv2.COLOR_RGB2BGR)
        
        # Display the first image
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))

        # Display the first image
        axes[0].imshow(reference)
        axes[0].axis('off')  # Hide the axis
        axes[0].set_title('Image 1')
        
        # Display the second image
        axes[1].imshow(output)
        axes[1].axis('off')  # Hide the axis
        axes[1].set_title('Image 2')
        
        # Show the plot
        plt.tight_layout()
        plt.show()
        return output
    def compute_threshold(image):

        # Calculate the histogram
        hist = cv2.calcHist([image], [0], None, [256], [0, 256])
        hist = hist.flatten()
        
        # Find the peak intensity (brightest subject peak)
        brightest_peak = np.argmax(hist[128:]) + 128  # Assume the brighter region is in the upper half
        
        # Find the valley (minimum intensity) between the peaks
        background_peak = np.argmax(hist[:brightest_peak])
        valley = np.argmin(hist[background_peak:brightest_peak]) + background_peak
        
        plt.figure(figsize=(10, 5))
        plt.plot(hist, label="Histogram")
        plt.axvline(x=valley, color='red', linestyle='--', label=f'Threshold = {valley}')
        plt.legend()
        plt.show()


        return valley,brightest_peak
        



    # def divide_image_based_on_centers(image, centers):
      
    #     """
    #     Divide the image into 3 parts based on 3 centers, considering half the distance between each pair of centers in both x and y.
        
    #     Parameters:
    #         image (numpy.ndarray): The input image.
    #         centers (list of tuples): The three centers as (x, y) coordinates.
        
    #     Returns:
    #         list of numpy.ndarray: Three image parts divided based on the centers.
    #     """
    #     # Sort centers based on x-coordinate to ensure proper order
    #     centers = sorted(centers, key=lambda x: x[1])
    
    #     # Unpack centers
    #     center1, center2, center3 = centers
    
    #     # Calculate the horizontal midpoints (half the distance between consecutive centers)
    #     midpoint1_x = (center1[1] + center2[1]) / 2
    #     midpoint2_x = (center2[1] + center3[1]) / 2
    
    #     # Get image dimensions
    #     height, width = image.shape[:2]
        
    #     # Define the division points along the x-axis
    #     division1_x = midpoint1_x
    #     division2_x = midpoint2_x
    
    #     # Part 1: From the left edge to the first division point
    #     part1 = image[:, :int(division1_x)]
        
    #     # Part 2: Between the two division points
    #     part2 = image[:, int(division1_x):int(division2_x)]
        
    #     # Part 3: From the second division point to the right edge
    #     part3 = image[:, int(division2_x):]
    
    #     return [part1, part2, part3]
    
    def divide_image_based_on_centers(image, centers):
        """
        Divide the image into 3 parts based on 3 centers, considering half the distance between each pair of centers in both x and y.
    
        Parameters:
            image (numpy.ndarray): The input image.
            centers (list of tuples): The three centers as (x, y) coordinates.
    
        Returns:
            list of tuples: Each tuple contains a sub-image and its bounding box coordinates (y_min, x_min).
        """
        # Sort centers based on x-coordinate to ensure proper order
        centers = sorted(centers, key=lambda x: x[1])
    
        # Unpack centers
        center1, center2, center3 = centers
    
        # Calculate the horizontal midpoints (half the distance between consecutive centers)
        midpoint1_x = (center1[1] + center2[1]) / 2
        midpoint2_x = (center2[1] + center3[1]) / 2
    
        # Get image dimensions
        height, width = image.shape[:2]
    
        # Define the division points along the x-axis
        division1_x = int(midpoint1_x)
        division2_x = int(midpoint2_x)
    
        # Part 1: From the left edge to the first division point
        part1 = image[:, :division1_x]
        bbox1 = (0, 0)  # (y_min, x_min)
        
        # Part 2: Between the two division points
        part2 = image[:, division1_x:division2_x]
        bbox2 = (0, division1_x)  # (y_min, x_min)
        
        # Part 3: From the second division point to the right edge
        part3 = image[:, division2_x:]
        bbox3 = (0, division2_x)  # (y_min, x_min)
    
        return [part1, part2, part3],[bbox1, bbox2, bbox3] 

    
    def detect_and_plot_circle_centers(image, dp=1.2, min_dist=200, param1=50, param2=30, min_radius=50, max_radius=100):
        """
        Detect incomplete circles in an image and plot their centers.
    
        Parameters:
            image (numpy.ndarray): Input image (grayscale or color).
            dp (float): Inverse ratio of the accumulator resolution to the image resolution (default is 1.2).
            min_dist (int): Minimum distance between detected circle centers (default is 20).
            param1 (int): Higher threshold for the Canny edge detector (default is 50).
            param2 (int): Accumulator threshold for the circle centers at the detection stage (default is 30).
            min_radius (int): Minimum circle radius (default is 0).
            max_radius (int): Maximum circle radius (default is 0).
    
        Returns:
            numpy.ndarray: Image with plotted circle centers.
        """
        # Convert to grayscale if the input image is in color
        if len(image.shape) == 3:
            gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray_image = image
    
        # Apply Gaussian blur to reduce noise
        blurred_image = cv2.GaussianBlur(gray_image, (9, 9), 2)
    
        # Detect circles using the Hough Circle Transform
        circles = cv2.HoughCircles(
            blurred_image,
            cv2.HOUGH_GRADIENT,
            dp=dp,
            minDist=min_dist,
            param1=param1,
            param2=param2,
            minRadius=min_radius,
            maxRadius=max_radius
        )
    
        # Create a copy of the original image to plot on
        output_image = image.copy()
        if len(image.shape) == 2:  # If grayscale, convert to color for plotting
            output_image = cv2.cvtColor(output_image, cv2.COLOR_GRAY2BGR)
    
        # If circles are detected, draw them
        if circles is not None:
            circles = np.uint16(np.around(circles))
            for circle in circles[0, :]:
                x, y, radius = circle
                # Draw the circle's center
                cv2.circle(output_image, (x, y), 5, (0, 255, 0), -1)  # Green dot for center
                # Optionally, draw the circle outline
                cv2.circle(output_image, (x, y), radius, (255, 0, 0), 2)  # Blue circle outline
    
        return output_image, circles

    def connect_nearby_components(binary_image, kernel_size=(2,2), iterations=10):
       
        
        # Ensure the image is binary
        _, binary_image = cv2.threshold(binary_image, 127, 255, cv2.THRESH_BINARY)
    
        # Define a structuring element (kernel)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size)
    
        # Perform dilation to connect nearby components
        dilated_image = cv2.dilate(binary_image, kernel, iterations=iterations)
    
        # Perform erosion to refine the result (optional, removes extra expansion)
        connected_components = cv2.erode(dilated_image, kernel, iterations=iterations)
        
        
        plt.figure(figsize=(10, 5))
        plt.subplot(1, 2, 1)
        plt.title("Original Binary Image")
        plt.imshow(binary_image, cmap='gray')
        
        plt.subplot(1, 2, 2)
        plt.title("Connected Components")
        plt.imshow(connected_components, cmap='gray')
        
        plt.show()

    
        return connected_components
    
    
    def enhance_image_quality(img):

        
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Step 1: Denoise the image
        denoised = cv2.fastNlMeansDenoisingColored(img, None, h=10, hColor=10, templateWindowSize=7)
        
        # Step 2: Apply Histogram Equalization for Contrast Enhancement
        gray_equalized = cv2.equalizeHist(gray)
        
        # Step 3: Sharpen the image using a kernel
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        sharpened = cv2.filter2D(denoised, -1, kernel)
        
        # Step 4: Resize the image (optional, for upscaling or downscaling)
        height, width = sharpened.shape[:2]
        upscale_factor = 1.5
        resized = cv2.resize(sharpened, (int(width * upscale_factor), int(height * upscale_factor)), interpolation=cv2.INTER_CUBIC)
        
        # Display results
        plt.figure(figsize=(15, 10))
        plt.subplot(2, 3, 1), plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), plt.title("Original Image"), plt.axis('off')
        plt.subplot(2, 3, 2), plt.imshow(cv2.cvtColor(denoised, cv2.COLOR_BGR2RGB)), plt.title("Denoised"), plt.axis('off')
        plt.subplot(2, 3, 3), plt.imshow(gray_equalized, cmap='gray'), plt.title("Contrast Enhanced (Gray)"), plt.axis('off')
        plt.subplot(2, 3, 4), plt.imshow(cv2.cvtColor(sharpened, cv2.COLOR_BGR2RGB)), plt.title("Sharpened"), plt.axis('off')
        plt.subplot(2, 3, 5), plt.imshow(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)), plt.title("Resized"), plt.axis('off')
        plt.show()
        
        return resized
    
    def read_image_correct_orientation(filename):
        image = Image.open(filename)
        try:
            for orientation in ExifTags.TAGS.keys():
                if ExifTags.TAGS[orientation] == 'Orientation':
                    break
            exif = image._getexif()
            if exif is not None:
                orientation_value = exif.get(orientation, None)
                if orientation_value == 3:
                    image = image.rotate(180, expand=True)
                elif orientation_value == 6:
                    image = image.rotate(270, expand=True)
                elif orientation_value == 8:
                    image = image.rotate(90, expand=True)
        except Exception as e:
            raise Exception(f"No EXIF orientation correction applied: {e}")
        
        
        # Convert to numpy OpenCV format
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
            
