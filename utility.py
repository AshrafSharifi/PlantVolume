import cv2
import numpy as np
import matplotlib.pyplot as plt
from plantcv import plantcv as pcv
from scipy.spatial import ConvexHull

class utility:
    
    
    def get_roi_from_binary_image(binary_image):
        # Find contours of the white regions
        contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if len(contours) == 0:
            return None  # No foreground found

        # Get the largest contour assuming ROI is the largest white area
        largest_contour = max(contours, key=cv2.contourArea)

        # Get bounding rectangle (x, y, width, height)
        x, y, w, h = cv2.boundingRect(largest_contour)

        # Calculate bottom-right corner
        y1, x1 = y, x
        y2, x2 = y + h, x + w

        return (y1, x1, y2, x2)
    
    @staticmethod
    def find_largest_roi_index(rois):
        if not isinstance(rois, np.ndarray):
            rois = np.array(rois)
        heights = rois[:, 2] - rois[:, 0]
        widths = rois[:, 3] - rois[:, 1]
        areas = heights * widths
        return int(np.argmax(areas))

    @staticmethod
    def mask_outside_roi_binary(binary_image, roi):
        y1, x1, y2, x2 = roi
        masked = np.zeros_like(binary_image)
        masked[y1:y2, x1:x2] = binary_image[y1:y2, x1:x2]
        return masked

    @staticmethod
    def fit_circle(x, y):
        A = np.column_stack((2*x, 2*y, np.ones_like(x)))
        b = x**2 + y**2
        c, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        xc, yc = c[0], c[1]
        r = np.sqrt(c[2] + xc**2 + yc**2)
        return xc, yc, r


    def calculate_Pot_diameter(image, roi_coords):
        a_channel = pcv.rgb2gray_lab(rgb_img=image, channel="a")
        inverted_a = pcv.invert(a_channel)
        kernel = np.ones((5, 5), np.uint8)
        inverted_a = cv2.morphologyEx(inverted_a, cv2.MORPH_CLOSE, kernel)
        plt.imshow(inverted_a)
        plt.axis('off')
        plt.show()

        b_thresh = pcv.threshold.binary(gray_img=inverted_a, threshold=131, object_type='light')
        plt.imshow(b_thresh)
        plt.show()

        m_channel = pcv.rgb2gray_cmyk(rgb_img=image, channel="m")
        _, binary_img = cv2.threshold(m_channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary_img = utility.mask_outside_roi_binary(binary_img, roi_coords)

        plt.imshow(binary_img)
        plt.show()

        points = np.column_stack(np.where(binary_img > 0))
        hull = ConvexHull(points)
        hull_pts = points[hull.vertices]
        x = hull_pts[:, 1]
        y = hull_pts[:, 0]

        xc, yc, r = utility.fit_circle(x, y)

        output = cv2.cvtColor(binary_img, cv2.COLOR_GRAY2BGR)
        cv2.circle(output, (int(xc), int(yc)), int(r), (0, 0, 255), 15)
        cv2.circle(output, (int(xc), int(yc)), 4, (255, 0, 0), -1)

        plt.imshow(cv2.cvtColor(output, cv2.COLOR_BGR2RGB))
        plt.title("Best-Fit Circle to Convex Hull")
        plt.axis("off")
        plt.show()

        print(f"Center: ({xc:.2f}, {yc:.2f}), Diameter: {2*r:.2f}")
        return 2*r
