import os
import pandas as pd
import numpy as np
import cv2
import shutil
import ast  

TARGET_SIZE = 224            
MIN_CROP_SIZE = 64           
CONTEXT_PADDING_RATIO = 0.9  

def parse_bbox(bbox_str):

    try:
        if '[' in str(bbox_str):
            return ast.literal_eval(bbox_str)
        else:
            return [float(x) for x in str(bbox_str).split(',')]
    except Exception as e:
        print(f"Error parsing bbox: {bbox_str} -> {e}")
        return None

def compute_crop_coords(bbox, image_shape, min_size=MIN_CROP_SIZE, padding_ratio=CONTEXT_PADDING_RATIO):
    
    x1, y1, x2, y2 = bbox
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

    center_x = (x1 + x2) // 2
    center_y = (y1 + y2) // 2

    width = abs(x2 - x1)
    height = abs(y2 - y1)
    max_dim = max(width, height)

    crop_size = max(int(max_dim * (1 + padding_ratio)), min_size)
    half_size = crop_size // 2

    r_min = center_y - half_size
    r_max = center_y + half_size
    c_min = center_x - half_size
    c_max = center_x + half_size
    
    img_h, img_w = image_shape[:2]

    if r_min < 0: 
        r_max += abs(r_min)
        r_min = 0
    if c_min < 0: 
        c_max += abs(c_min)
        c_min = 0
    
    if r_max > img_h: 
        r_min -= (r_max - img_h)
        r_max = img_h
    if c_max > img_w: 
        c_min -= (c_max - img_w)
        c_max = img_w

    r_min = max(0, r_min)
    c_min = max(0, c_min)
        
    return int(r_min), int(r_max), int(c_min), int(c_max)


def crop_and_resize_dataset(csv_path, input_root, output_root):
    
    print("--- Step 1: Loading CSV and Mapping BBoxes ---")
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return

    sample_bbox_map = {}
    for index, row in df.iterrows():
 
        series = str(row['series']).strip()
        key_slice = str(row['key_slice']).strip()
        folder_name = f"{series}_k{key_slice}"

        raw_bbox = row['Bounding_boxes']
        bbox = parse_bbox(raw_bbox)
        
        if bbox:
            sample_bbox_map[folder_name] = bbox

    print(f"Mapped {len(sample_bbox_map)} samples with bounding boxes.")

    if not os.path.exists(input_root):
        print(f"Input folder not found: {input_root}")
        return

    processed_count = 0
 
    organs = [d for d in os.listdir(input_root) if os.path.isdir(os.path.join(input_root, d))]
    
    for organ in organs:
        organ_path = os.path.join(input_root, organ)
        samples = [d for d in os.listdir(organ_path) if os.path.isdir(os.path.join(organ_path, d))]
        
        print(f"\nProcessing Organ: {organ} ({len(samples)} samples)")
        
        for sample_name in samples:
            sample_input_path = os.path.join(organ_path, sample_name)
  
            if sample_name not in sample_bbox_map:
                print(f"Skipping {sample_name}: No bbox found in CSV.")
                continue
            
            bbox = sample_bbox_map[sample_name]

            images_in_dir = os.path.join(sample_input_path, "images")
            masks_in_dir = os.path.join(sample_input_path, "masks")
            
            if not os.path.exists(images_in_dir) or not len(os.listdir(images_in_dir)) > 0:
                print(f"Skipping {sample_name}: Empty or missing images folder.")
                continue

            first_img_name = os.listdir(images_in_dir)[0]
            first_img = cv2.imread(os.path.join(images_in_dir, first_img_name))
            
            if first_img is None:
                continue
                
            img_h, img_w = first_img.shape[:2]
            r_min, r_max, c_min, c_max = compute_crop_coords(bbox, (img_h, img_w))
    
            sample_out_path = os.path.join(output_root, organ, sample_name)
            images_out_dir = os.path.join(sample_out_path, "images")
            masks_out_dir = os.path.join(sample_out_path, "masks")
            
            os.makedirs(images_out_dir, exist_ok=True)
            os.makedirs(masks_out_dir, exist_ok=True)

            for img_file in os.listdir(images_in_dir):
                if not img_file.endswith('.png'): continue
                
                src_img = cv2.imread(os.path.join(images_in_dir, img_file))
                
                # Crop
                cropped_img = src_img[r_min:r_max, c_min:c_max]
                
                # Resize (Linear for Images)
                resized_img = cv2.resize(cropped_img, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_LINEAR)
                
                cv2.imwrite(os.path.join(images_out_dir, img_file), resized_img)

            if os.path.exists(masks_in_dir):
                for mask_file in os.listdir(masks_in_dir):
                    if not mask_file.endswith('.png'): continue
                    
                    src_mask = cv2.imread(os.path.join(masks_in_dir, mask_file), cv2.IMREAD_GRAYSCALE)
                    
                    # Crop
                    cropped_mask = src_mask[r_min:r_max, c_min:c_max]
                    
                    resized_mask = cv2.resize(cropped_mask, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_NEAREST)
                    
                    cv2.imwrite(os.path.join(masks_out_dir, mask_file), resized_mask)
            
            processed_count += 1
            
    print(f"\nDone! Processed {processed_count} samples.")
    print(f"Final dataset saved to: {output_root}")


CSV_FILE = '3DLand/3DLAND_Info.csv'

INPUT_DATASET_2D = 'medsam_masks/extract_Dataset'

OUTPUT_CROPPED_DIR = 'medsam_masks/Final_Dataset'

crop_and_resize_dataset(CSV_FILE, INPUT_DATASET_2D, OUTPUT_CROPPED_DIR)