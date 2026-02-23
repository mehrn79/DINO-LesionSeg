import os
import pandas as pd
import numpy as np
import cv2
import ast
import re

TARGET_SIZE = 224             
MIN_CROP_SIZE = 64            
CONTEXT_PADDING_RATIO = 0.9   
NEIGHBOR_RANGE = 5          


def parse_bbox(bbox_str):
    try:
        if '[' in str(bbox_str):
            return ast.literal_eval(bbox_str)
        else:
            return [float(x) for x in str(bbox_str).split(',')]
    except: return None

def extract_number_from_filename(filename):
    s = re.findall(r'\d+', filename)
    return int(s[-1]) if s else None

def rotate_and_flip(image_np):
   
    rotated = np.rot90(image_np, k=1)
    flipped = np.flipud(rotated)
    return flipped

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
    
    if r_min < 0: r_max += abs(r_min); r_min = 0
    if c_min < 0: c_max += abs(c_min); c_min = 0
    if r_max > img_h: r_min -= (r_max - img_h); r_max = img_h
    if c_max > img_w: c_min -= (c_max - img_w); c_max = img_w
    
    return int(max(0, r_min)), int(r_max), int(max(0, c_min)), int(c_max)


def process_medsam_masks_based_on_gt(csv_path, reference_gt_dir, raw_medsam_dir, output_dir):

    print("--- Loading CSV ---")
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return

    csv_map = {}
    for index, row in df.iterrows():
        series = str(row['series']).strip()
        key_slice_str = str(row['key_slice']).strip()
        folder_name = f"{series}_k{key_slice_str}"
        
        raw_bbox = row['Bounding_boxes']
        bbox = parse_bbox(raw_bbox)
        
        if bbox:
            csv_map[folder_name] = {
                'bbox': bbox,
                'key_slice': int(key_slice_str)
            }

    print(f"Loaded CSV info for {len(csv_map)} samples.")

    if not os.path.exists(reference_gt_dir):
        print(f"Reference directory not found: {reference_gt_dir}")
        return

    processed_count = 0

    organs = [d for d in os.listdir(reference_gt_dir) if os.path.isdir(os.path.join(reference_gt_dir, d))]
    
    for organ in organs:
        organ_path_ref = os.path.join(reference_gt_dir, organ)
        samples = [d for d in os.listdir(organ_path_ref) if os.path.isdir(os.path.join(organ_path_ref, d))]
        
        print(f"\nProcessing Organ: {organ} ({len(samples)} samples)...")
        
        for sample_name in samples:
            if sample_name not in csv_map:
                print(f"[SKIP] {sample_name} not found in CSV.")
                continue
            
            sample_info = csv_map[sample_name]
            bbox = sample_info['bbox']
            key_slice = sample_info['key_slice']
            
            src_sample_path = os.path.join(raw_medsam_dir, sample_name)

            if not os.path.exists(src_sample_path):
                src_sample_path = os.path.join(raw_medsam_dir, organ, sample_name)
            
            if not os.path.exists(src_sample_path):

                print(f"[MISSING SOURCE] Raw MedSAM folder not found for: {sample_name}")
                continue

            dest_sample_path = os.path.join(output_dir, organ, sample_name)
            os.makedirs(dest_sample_path, exist_ok=True)

            target_range = range(key_slice - NEIGHBOR_RANGE, key_slice + NEIGHBOR_RANGE + 1)

            all_files = os.listdir(src_sample_path)

            slice_file_map = {}
            for f in all_files:
                if f.endswith('.png') or f.endswith('.jpg'):
                    num = extract_number_from_filename(f)
                    if num is not None:
                        slice_file_map[num] = f

            files_saved = 0
        
            sample_h, sample_w = 512, 512 
            if len(slice_file_map) > 0:
                
                first_k = list(slice_file_map.keys())[0]
                temp_img = cv2.imread(os.path.join(src_sample_path, slice_file_map[first_k]), cv2.IMREAD_GRAYSCALE)
                if temp_img is not None:
                    sample_h, sample_w = temp_img.shape

            r_min, r_max, c_min, c_max = compute_crop_coords(bbox, (sample_h, sample_w))

            for s_num in target_range:
                if s_num in slice_file_map:
                    fname = slice_file_map[s_num]
                    fpath = os.path.join(src_sample_path, fname)
                    
                    img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
                    if img is None: continue
 
                    cropped = img[r_min:r_max, c_min:c_max]
                    if cropped.size == 0: continue

                    transformed = rotate_and_flip(cropped)

                    resized = cv2.resize(transformed, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_NEAREST)

                    save_name = f"{s_num:03d}.png"
                    cv2.imwrite(os.path.join(dest_sample_path, save_name), resized)
                    files_saved += 1
            
            if files_saved > 0:
                processed_count += 1
                
    print(f"\nProcessing Complete.")
    print(f"Total Samples Processed: {processed_count}")
    print(f"Output Directory: {output_dir}")


CSV_FILE = '/3DLand/3DLAND_Info.csv'

REFERENCE_GT_DIR = '/medsam_masks/Final_Dataset_A' 

MEDSAM_RAW_SOURCE = '/MedSAM2/results/orginal_3D_mask'

OUTPUT_FINAL = '/media/external20/mehran_advand/3Dlocalization/medsam_masks/medsam_mask_B'

if __name__ == "__main__":
    process_medsam_masks_based_on_gt(CSV_FILE, REFERENCE_GT_DIR, MEDSAM_RAW_SOURCE, OUTPUT_FINAL)