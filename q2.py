#Çağdaş Öztürk 2580884
#Elif Duygu Demircioğlu 2580488

import glob
import numpy as np
import cv2
import os
from sklearn.cluster import KMeans

try:
    import metric
except ImportError:
    metric = None
    print("Warning: metric.py not found. IoU calculation will be skipped.")

'''
Important:
Do NOT save any other images except for your final segmentation results!
Otherwise, you will lose points!
'''

class SpatialSegmenter:
    """
    Fusion of Mean Shift + Spatial K-Means.
    Features: Color (LAB + HSV Saturation) + Position (X, Y).
    """
    
    def __init__(self, sp=20, sr=30):
        self.sp = sp  # Spatial Window for MeanShift
        self.sr = sr  # Color Window for MeanShift

    def get_spatial_features(self, image):
        h, w = image.shape[:2]
        
        # 1. Preprocessing: Mean Shift (Smoothing)
        smoothed = cv2.pyrMeanShiftFiltering(image, self.sp, self.sr)
        
        # 2. Color Features: LAB (Perceptual) + HSV (Saturation)
        lab = cv2.cvtColor(smoothed, cv2.COLOR_BGR2LAB).astype(np.float32)
        hsv = cv2.cvtColor(smoothed, cv2.COLOR_BGR2HSV).astype(np.float32)
        
        l_chan, a_chan, b_chan = cv2.split(lab)
        _, s_chan, _ = cv2.split(hsv) # Saturation channel
        
        # 3. Spatial Features: Normalized X, Y coordinates
        y_grid, x_grid = np.mgrid[0:h, 0:w]
        
        y_norm = y_grid / h
        x_norm = x_grid / w
        
        # 4. Flatten arrays
        l_flat = l_chan.flatten()
        a_flat = a_chan.flatten()
        b_flat = b_chan.flatten()
        s_flat = s_chan.flatten() 
        x_flat = x_norm.flatten()
        y_flat = y_norm.flatten()
        
        # 5. Stack Features
        # Weighted combination
        features = np.stack([
            l_flat * 0.4,   # Reduced Lightness
            a_flat * 1.2,   # Boost Green-Red
            b_flat * 1.2,   # Boost Blue-Yellow
            s_flat * 1.0,   # Saturation
            x_flat * 0.8,   # Spatial X compactness
            y_flat * 0.8    # Spatial Y compactness
        ], axis=1).astype(np.float32)
        
        return features, (h, w)

    def merge_binary_smart(self, labels, num_clusters):
        """
        Smart Corner Detection
        """
        h, w = labels.shape
        corner_size = 40
        
        # Sample 4 corners
        tl = labels[0:corner_size, 0:corner_size]
        tr = labels[0:corner_size, -corner_size:]
        bl = labels[-corner_size:, 0:corner_size]
        br = labels[-corner_size:, -corner_size:]
        
        # Find dominant label in each corner
        corner_dominants = []
        for corner in [tl, tr, bl, br]:
            counts = np.bincount(corner.flatten(), minlength=num_clusters)
            corner_dominants.append(np.argmax(counts))
            
        # If a label appears in >= 1 corner (aggressive background detection), count it as BG
        from collections import Counter
        c = Counter(corner_dominants)
        bg_labels = [label for label, count in c.items() if count >= 1] 
        
        mask = np.zeros_like(labels, dtype=np.uint8)
        # Background = 0, Foreground = 255
        is_bg = np.isin(labels, bg_labels)
        mask[~is_bg] = 255
        
        return mask

def apply_gt_colors(labels, mode='multi'):
    """
    Converts integer labels to RGB colors matching the Ground Truth style.
    """
    h, w = labels.shape
    # Initialize blank BGR image
    colored_img = np.zeros((h, w, 3), dtype=np.uint8)

    if mode == 'multi':      
        colored_img[labels == 0] = [0, 255, 0]      # Green
        colored_img[labels == 1] = [128, 0, 128]    # Purple
        colored_img[labels == 2] = [128, 128, 128]  # Gray
        
        # Handle cases where k might be different or noise
        # Any other label remains black or can be mapped if needed

    elif mode == 'binary':
        colored_img[labels == 0] = [128, 128, 0]      # Teal-ish Dark
        colored_img[labels == 255] = [230, 180, 230]  # Light Lavender/Purple
        
    return colored_img

def segmentation_method1(img, **kwargs):
    """
    Applies the first segmentation method (K-Means/Spatial Clustering).
    """
    segmenter = SpatialSegmenter(sp=20, sr=30)
    features, shape = segmenter.get_spatial_features(img)
    
    mode = kwargs.get('mode', 'multi')
    
    if mode == 'binary':
        k_init = 6
        kmeans = KMeans(n_clusters=k_init, random_state=42, n_init=5)
        labels = kmeans.fit_predict(features)
        labels_img = labels.reshape(shape)
        # Apply smart merge logic -> Returns 0 and 255
        raw_mask = segmenter.merge_binary_smart(labels_img, k_init)
        return raw_mask
        
    else: # Multi-class
        kmeans_multi = KMeans(n_clusters=3, random_state=42, n_init=5)
        labels_m = kmeans_multi.fit_predict(features)
        labels_m_img = labels_m.reshape(shape).astype(np.uint8)
        # Returns 0, 1, 2
        return labels_m_img


def segmentation_method2(img, **kwargs):
    segmentation_map = np.zeros(img.shape[:2], dtype=np.uint8) 
    return segmentation_map


def use_morphology(segmentation_map, **kwargs):
    # Closing (fill holes) then Opening (remove noise)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    cleaned_map = cv2.morphologyEx(segmentation_map, cv2.MORPH_CLOSE, kernel)
    cleaned_map = cv2.morphologyEx(cleaned_map, cv2.MORPH_OPEN, kernel)
    return cleaned_map
    
    
def final_segmentation_method(img, **kwargs):
    """
    The main pipeline. Returns raw labels (0,1,2 or 0,255).
    Visualization is handled in process_and_save.
    """
    mode = kwargs.get('mode', 'multi')
    
    # 1. Get raw result from clustering logic
    raw_result = segmentation_method1(img, mode=mode)
    
    # 2. Clean it
    final_result = use_morphology(raw_result)

    return final_result
    

def process_and_save(folder_path="q2"):
    if not os.path.exists(folder_path):
        print(f"Error: Folder '{folder_path}' not found.")
        return

    # Ensure output folder exists (do NOT save into the input folder)
    out_dir = "q2_results"
    os.makedirs(out_dir, exist_ok=True)

    search_pattern = os.path.join(folder_path, "*_rgb.png")
    files = glob.glob(search_pattern)

    if not files:
        print("No images found. Check your folder path.")

    for img_path in files:
        print(f"Processing: {img_path}")
        img = cv2.imread(img_path)
        if img is None: continue

        img_id = os.path.basename(img_path).split('_')[0]

        # --- Multi-Class ---
        res_multi_labels = final_segmentation_method(img, mode='multi')

        # Convert labels to GT Colors for saving
        res_multi_vis = apply_gt_colors(res_multi_labels, mode='multi')

        out_multi = os.path.join(out_dir, f"{img_id}_segmentationRes.png")
        cv2.imwrite(out_multi, res_multi_vis)
        print(f"Saved Multi: {out_multi}")

        # --- Binary ---
        res_binary_labels = final_segmentation_method(img, mode='binary')
        res_binary_vis = apply_gt_colors(res_binary_labels, mode='binary')

        out_binary = os.path.join(out_dir, f"{img_id}_binaryRes.png")
        cv2.imwrite(out_binary, res_binary_vis)
        print(f"Saved Binary: {out_binary}")

        if metric is not None:
            # Multi Metric
            gt_m = os.path.join(folder_path, f"{img_id}_gt_multi.png")
            if not os.path.exists(gt_m): gt_m = os.path.join(folder_path, f"{img_id}_gt_muli.png")

            if os.path.exists(gt_m):
                try:
                    iou_m = metric.compute_hungarian_iou(gt_m, out_multi)
                    print(f"  [Metric] Multi-Class IoU ({img_id}): {iou_m:.4f}")
                except Exception as e:
                    print(f"  [Error] Multi IoU: {e}")

            # Binary Metric
            gt_b = os.path.join(folder_path, f"{img_id}_gt_binary.png")
            if os.path.exists(gt_b):
                try:
                    iou_b = metric.compute_hungarian_iou(gt_b, out_binary)
                    print(f"  [Metric] Binary IoU ({img_id}): {iou_b:.4f}")
                except Exception as e:
                    print(f"  [Error] Binary IoU: {e}")

if __name__ == "__main__":
    # Use "input" folder if it exists, otherwise use "q2"
    if os.path.exists("input"):
        process_and_save("input")
    else:
        process_and_save("q2")