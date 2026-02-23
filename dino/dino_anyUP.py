import os
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision import transforms as T
from pathlib import Path
from transformers import AutoImageProcessor, Dinov2Model
from sklearn.decomposition import PCA
import shutil

NEIGHBOR_RANGE = 5 


def process_folder_with_anyup(png_folder, out_folder, model, anyup, save_rgb=False, num_pca=50):
    folder_name = os.path.basename(png_folder)

    key_slice_idx = -1
    if "_k" in folder_name:
        try:
        
            key_str = folder_name.rsplit("_k", 1)[-1]
            key_slice_idx = int(key_str)
        except ValueError:
            print(f"[WARN] Could not parse key slice from folder name: {folder_name}. Processing ALL slices.")
    
    if key_slice_idx == -1:
        print(f"[WARN] No key slice found for {folder_name}, skipping filtering.")

    all_filenames = sorted([f for f in os.listdir(png_folder) if f.endswith(".png")])
    target_filenames = []

    if key_slice_idx != -1:
        min_slice = key_slice_idx - NEIGHBOR_RANGE
        max_slice = key_slice_idx + NEIGHBOR_RANGE
        
        for fname in all_filenames:
            try:
                slice_num = int(fname.replace(".png", ""))
                if min_slice <= slice_num <= max_slice:
                    target_filenames.append(fname)
            except ValueError:
                continue
    else:
        target_filenames = all_filenames

    if not target_filenames:
        print(f"[SKIP] No images found in range [{min_slice}, {max_slice}] for {folder_name}")
        return

    os.makedirs(out_folder, exist_ok=True)
    if save_rgb:
        os.makedirs(os.path.join(out_folder, "rgb"), exist_ok=True)

    transform = T.Compose([
        T.Resize(224),
        T.CenterCrop((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    device = next(model.parameters()).device

    for fname in tqdm(target_filenames, desc=f"Processing {folder_name} (Range: {min_slice}-{max_slice})"):
        fpath = os.path.join(png_folder, fname)
        img_gray = np.array(Image.open(fpath).convert("L"))
        if img_gray is None:
            continue

        img_rgb = np.stack([img_gray] * 3, axis=-1)
        img_pil = Image.fromarray(img_rgb)

        image_tensor = transform(img_pil).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(pixel_values=image_tensor)
            lr_features = outputs.last_hidden_state[:, 1:, :] # (B, 256, 768)
            B, N, C = lr_features.shape
            h = w = int(N ** 0.5) # 16x16
            lr_features = lr_features.reshape(B, h, w, C).permute(0, 3, 1, 2).contiguous()

        # AnyUp Upsampling
        with torch.no_grad():
            hr_features = anyup(image_tensor, lr_features) # (1, 768, 224, 224)
            hr_feat = hr_features.squeeze(0).contiguous()

        # PCA Reduction
        with torch.no_grad():
            hr_feat_np = hr_feat.cpu().numpy()
            C, H, W = hr_feat_np.shape
            hr_feat_np = hr_feat_np.reshape(C, H * W).T
            
            pca = PCA(n_components=num_pca)
            pca_out_np = pca.fit_transform(hr_feat_np)
            
            pca_tensor = torch.from_numpy(pca_out_np.T).reshape(num_pca, H, W)


        out_file = os.path.join(out_folder, fname.replace(".png", ".pt"))
        torch.save(pca_tensor.cpu(), out_file)

def extract_features_from_folder(input_root, output_root, model, anyup):
    print(f"\n=== Extracting Features from: {input_root} ===")
    
    input_base_dir = Path(input_root)
    output_base_dir = Path(output_root)
    output_base_dir.mkdir(parents=True, exist_ok=True)
    
    sample_folders = [f for f in input_base_dir.iterdir() if f.is_dir()]
    
    print(f"Found {len(sample_folders)} sample folders.")
    
    for sample_folder in sample_folders:
        folder_name = sample_folder.name
  
        patient_output_dir = output_base_dir / folder_name

        process_folder_with_anyup(
            str(sample_folder), 
            str(patient_output_dir), 
            model, 
            anyup, 
            save_rgb=False, 
            num_pca=50
        )
        
    print(f"\nAll features saved to: {output_base_dir}")


if __name__ == "__main__":
    CROPPED_IMAGES_DIR = "dino_prepared_samples_final" 
    FEATURES_OUTPUT_DIR = "dino_features_output"

    device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading models...")
    # DINOv2 Base
    model = Dinov2Model.from_pretrained("facebook/dinov2-base").to(device).eval()
    
    # AnyUp
    anyup = torch.hub.load("wimmerth/anyup", "anyup", verbose=False).to(device).eval()

    if os.path.exists(CROPPED_IMAGES_DIR):
        extract_features_from_folder(CROPPED_IMAGES_DIR, FEATURES_OUTPUT_DIR, model, anyup)
    else:
        print(f"Input directory not found: {CROPPED_IMAGES_DIR}")