import os
import json
import numpy as np
from pathlib import Path
from PIL import Image
import cv2
import matplotlib.pyplot as plt
import logging

# ====================== LOGGING CONFIGURATION ======================
logging.basicConfig(
    filename='mask_processing_log_final.txt',
    filemode='w',
    format='%(asctime)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger('').addHandler(console)

# ====================== CONFIGURATION ======================
JSON_INPUT_PATH = "dino/output_with_bbox.json" 

REFERENCE_MASK_DIR = Path("medsam_masks/3d_ground_truth")

OUTPUT_DIR = Path("3d_ground_truth")

TARGET_SIZE = 224            
MIN_CROP_SIZE = 64           
CONTEXT_PADDING_RATIO = 0.9  
NEIGHBOR_RANGE = 5 

# ====================== HELPER FUNCTIONS ======================

def rotate_patch(patch: np.ndarray) -> np.ndarray:
    
    rotated = np.rot90(patch, k=1)
    return np.flipud(rotated)

def compute_raw_crop_coords(bbox, image_shape, min_size=MIN_CROP_SIZE, padding_ratio=CONTEXT_PADDING_RATIO):
   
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
    
    img_h, img_w = image_shape
    
    if r_min < 0: r_max += abs(r_min); r_min = 0
    if c_min < 0: c_max += abs(c_min); c_min = 0
    if r_max > img_h: r_min -= (r_max - img_h); r_max = img_h
    if c_max > img_w: c_min -= (c_max - img_w); c_max = img_w
        
    return r_min, r_max, c_min, c_max

# ====================== MAIN PROCESSING ======================

def process_masks_fixed_naming(json_path):

    
    with open(json_path, 'r') as f:
        data_list = json.load(f)
    if isinstance(data_list, dict): data_list = [data_list]
        
    success_count = 0
    
    for i, item in enumerate(data_list):
        series_id = item.get('series_id', 'UNKNOWN')
        
        try:
            bbox = item['bbox']

            key_slice_idx = int(item['key_slice_index'])
            mask_folder_name = f"{series_id}_k{key_slice_idx}"
            specific_mask_dir = REFERENCE_MASK_DIR / mask_folder_name
            
            if not specific_mask_dir.exists():
                logging.warning(f"[{series_id}] SKIP: Mask folder not found: {mask_folder_name}")
                continue

            series_out_dir = OUTPUT_DIR / mask_folder_name
            series_out_dir.mkdir(parents=True, exist_ok=True)
            
            min_slice = key_slice_idx - NEIGHBOR_RANGE
            max_slice = key_slice_idx + NEIGHBOR_RANGE
            
            crop_coords = None
            saved_count = 0
            
            for z in range(min_slice, max_slice + 1):

                mask_path = specific_mask_dir / f"{z}.png"
                
                if not mask_path.exists():
                    mask_path_alt = specific_mask_dir / f"{str(z).zfill(3)}.png"
                    if mask_path_alt.exists():
                        mask_path = mask_path_alt
                    else:
                        continue 
                
                try:
                    mask_pil = Image.open(mask_path).convert("L")
                    mask_np = np.array(mask_pil)
                except Exception as e:
                    logging.error(f"Error reading mask {mask_path}: {e}")
                    continue
                
                if crop_coords is None:
                    crop_coords = compute_raw_crop_coords(bbox, mask_np.shape)
                    rmin, rmax, cmin, cmax = crop_coords
                
                crop_raw = mask_np[rmin:rmax, cmin:cmax]
                if crop_raw.size == 0: continue

                crop_rotated = rotate_patch(crop_raw)

                final_pil = Image.fromarray(crop_rotated).resize((TARGET_SIZE, TARGET_SIZE), Image.NEAREST)
                final_np = np.array(final_pil)

                final_np = (final_np > 127).astype(np.uint8) * 255

                save_filename = f"{str(z).zfill(3)}.png"
                save_path = series_out_dir / save_filename
                
                plt.imsave(save_path, final_np, cmap="gray")
                saved_count += 1
            
            if saved_count > 0:
                success_count += 1
                logging.info(f"[{series_id}] Saved {saved_count} masks in '{mask_folder_name}'")
            else:
                logging.warning(f"[{series_id}] Folder found but no masks extracted in range {min_slice}-{max_slice}")

        except Exception as e:
            logging.error(f"[{series_id}] CRITICAL ERROR: {e}")
            continue

    print(f"\nProcessing Finished. {success_count}/{len(data_list)} samples processed.")
    print(f"Check 'mask_processing_log_final.txt' for details.")

if __name__ == "__main__":
    if os.path.exists(JSON_INPUT_PATH) and os.path.exists(REFERENCE_MASK_DIR):
        process_masks_fixed_naming(JSON_INPUT_PATH)
    else:
        print(f"Paths check failed:\nJSON: {JSON_INPUT_PATH}\nDIR: {REFERENCE_MASK_DIR}")