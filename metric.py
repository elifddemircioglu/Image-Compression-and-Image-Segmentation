#Çağdaş Öztürk 2580884
#Elif Duygu Demircioğlu 2580488

import numpy as np
import cv2
import os
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import confusion_matrix

#Intersection of Union for Question2
def compute_hungarian_iou(gt_path, pred_path):
    # 1. Load Images
    # Use 0 flag to load as grayscale (single channel indices)
    gt_map = cv2.imread(gt_path, 0)
    pred_map = cv2.imread(pred_path, 0)

    # Sanity Check: Ensure shapes match
    if gt_map.shape != pred_map.shape:
        return f"Error: Dimensions do not match {gt_map.shape} vs {pred_map.shape}"

    # Flatten arrays for metric computation
    gt_flat = gt_map.flatten()
    pred_flat = pred_map.flatten()

    # 2. Compute Confusion Matrix
    # Rows = GT classes, Cols = Student clusters
    labels = np.unique(np.concatenate((gt_flat, pred_flat)))
    cm = confusion_matrix(gt_flat, pred_flat, labels=labels)

    # 3. Hungarian Matching (The Magic Step)
    # We want to maximize the sum of the diagonal (correct matches)
    # linear_sum_assignment minimizes cost, so we pass -cm
    row_ind, col_ind = linear_sum_assignment(-cm)
    
    # 4. Calculate IoU with optimal mapping
    ious = []
    # We iterate only over the matched pairs found by the algorithm
    for gt_cls, pred_cls in zip(row_ind, col_ind):
        # Intersection: pixels that are GT_class AND (Student_class mapped to GT_class)
        # Since we are using the CM, this is just the value in the cell
        intersection = cm[gt_cls, pred_cls]
        
        # Union: All pixels that are GT_class + All pixels that are Student_class - Intersection
        sum_gt = cm[gt_cls, :].sum()
        sum_pred = cm[:, pred_cls].sum()
        union = sum_gt + sum_pred - intersection
        
        if union == 0:
            ious.append(0) # Handle edge cases
        else:
            ious.append(intersection / union)

    mean_iou = np.mean(ious)
    return mean_iou

# Usage
#score = compute_hungarian_iou("008_gt_multi.png","segmented_output.png")
#print(f"Student Grade (mIoU): {score:.4f}")

#MSE for Question 1
def calculate_mse(original_img_path, reconstructed_img_path):

    original_img = cv2.imread(original_img_path)
    reconstructed_img = cv2.imread(reconstructed_img_path)
    
    """
    Calculates Mean Squared Error (MSE) between two images.
    """
    # 1. Check dimensions
    if original_img.shape != reconstructed_img.shape:
        raise ValueError(f"Image dimensions do not match: {original_img.shape} vs {reconstructed_img.shape}")

    # 2. Convert to float to avoid uint8 overflow/underflow during subtraction
    # e.g., uint8(10) - uint8(20) = 246, but float(10) - float(20) = -10.0
    orig_f = original_img.astype(np.float64)
    recon_f = reconstructed_img.astype(np.float64)

    # 3. Calculate MSE
    # Sum of squared differences / Total number of pixels (H * W * Channels)
    mse = np.mean((orig_f - recon_f) ** 2)
    
    return mse

#Compression ratio for Question 1
def calculate_compression_ratio(original_path, compressed_path):
    """
    Calculates Compression Ratio (CR) based on file sizes on disk.
    Formula: Uncompressed Size / Compressed Size
    """
    if not os.path.exists(original_path) or not os.path.exists(compressed_path):
        raise FileNotFoundError("One of the image files was not found.")

    size_orig = os.path.getsize(original_path)
    size_comp = os.path.getsize(compressed_path)

    if size_comp == 0:
        return 0.0 # Avoid division by zero

    return size_orig / size_comp    

