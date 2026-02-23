import os
import json
import numpy as np
import nibabel as nib
from pathlib import Path
from PIL import Image
import cv2
import matplotlib.pyplot as plt
import logging

# ====================== LOGGING CONFIGURATION ======================
logging.basicConfig(
    filename='debug_log_final.txt',
    filemode='w',
    format='%(asctime)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger('').addHandler(console)

# ====================== CONFIGURATION ======================
JSON_INPUT_PATH = "/output_with_bbox.json" 

NIFTI_BASE_DIR = Path("DeepLesion/Images_nifti")

REFERENCE_MASK_DIR = Path("monai_wholeBody_ct_segmentation/MONAI")

OUTPUT_DIR = Path("dino_prepared_samples_final")

TARGET_SIZE = 256            
MIN_CROP_SIZE = 64           
CONTEXT_PADDING_RATIO = 0.9  
HU_MIN = -150
HU_MAX = 250

# ====================== HELPER FUNCTIONS ======================

def hu_to_uint8(slice_np: np.ndarray, hu_min=HU_MIN, hu_max=HU_MAX) -> np.ndarray:
    slice_np = np.clip(slice_np, hu_min, hu_max)
    norm = (slice_np - hu_min) / (hu_max - hu_min)
    return (norm * 255).astype(np.uint8)

def apply_clahe(image_uint8: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image_uint8)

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

def get_monai_slice_names(series_id, ref_dir):

    target_folder = ref_dir / series_id
    
    if not target_folder.exists():
        logging.error(f"MONAI folder missing: {target_folder}")
        return []

    indices_set = set()

    for file_path in target_folder.rglob("*_OUT.png"):
        try:

            parts = file_path.name.split('_')
            idx_str = parts[0]
            indices_set.add(int(idx_str))
        except ValueError:
            continue
            
    sorted_indices = sorted(list(indices_set))
    return sorted_indices

# ====================== MAIN PROCESSING ======================

def process_batch_final(json_path):
    logging.info(f"Starting FINAL processing. JSON: {json_path}")
    
    with open(json_path, 'r') as f:
        data_list = json.load(f)
    if isinstance(data_list, dict): data_list = [data_list]
        
    success_count = 0
    
    for i, item in enumerate(data_list):
        series_id = item.get('series_id', 'UNKNOWN')
        
        try:
            bbox = item['bbox']
            key_slice_idx = item['key_slice_index']  
     
            real_indices = get_monai_slice_names(series_id, REFERENCE_MASK_DIR)
            
            if not real_indices:
                logging.warning(f"[{series_id}] SKIP: No mask files found in MONAI folders.")
                continue

            nifti_path = NIFTI_BASE_DIR / f"{series_id}.nii.gz"
            if not nifti_path.exists():
                logging.warning(f"[{series_id}] SKIP: NIfTI file missing.")
                continue
                
            nifti_img = nib.load(str(nifti_path))
            vol_data = nifti_img.get_fdata() 

            rmin, rmax, cmin, cmax = compute_raw_crop_coords(bbox, vol_data.shape[:2])
       
            folder_name_with_key = f"{series_id}_k{key_slice_idx}"
            series_out_dir = OUTPUT_DIR / folder_name_with_key
            series_out_dir.mkdir(parents=True, exist_ok=True)
            
            saved_count = 0

            for local_z, real_idx in enumerate(real_indices):
    
                if local_z >= vol_data.shape[2]:
                    logging.warning(f"[{series_id}] Reached end of NIfTI volume at index {local_z}. Stopping.")
                    break

                raw_slice = vol_data[:, :, local_z]

                crop_raw = raw_slice[rmin:rmax, cmin:cmax]

                if crop_raw.size == 0: continue

                try:
                    crop_rotated = rotate_patch(crop_raw)
                    crop_enhanced = apply_clahe(hu_to_uint8(crop_rotated))
                    final_pil = Image.fromarray(crop_enhanced).resize((TARGET_SIZE, TARGET_SIZE), Image.LANCZOS)
                    final_np = np.array(final_pil)
   
                    save_path = series_out_dir / f"{str(real_idx).zfill(3)}.png"
                    plt.imsave(save_path, final_np, cmap="gray")
                    saved_count += 1
                    
                except Exception as e:
                    logging.error(f"[{series_id}] Error saving slice {real_idx}: {e}")
            
            if saved_count > 0:
                success_count += 1
                logging.info(f"[{series_id}] SUCCESS: Saved {saved_count} images in '{folder_name_with_key}'")
            else:
                logging.warning(f"[{series_id}] Folder created but NO images saved.")

        except Exception as e:
            logging.error(f"[{series_id}] CRITICAL ERROR: {e}")
            continue

    print(f"\nProcessing Finished. {success_count}/{len(data_list)} samples processed.")
    print(f"Check 'debug_log_final.txt' for details.")

if __name__ == "__main__":
    if os.path.exists(JSON_INPUT_PATH):
        process_batch_final(JSON_INPUT_PATH)
    else:
        print(f"File not found: {JSON_INPUT_PATH}")
