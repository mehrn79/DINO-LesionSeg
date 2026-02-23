import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm
import random
import torchvision.transforms.functional as TF
from collections import defaultdict
import matplotlib.pyplot as plt

CONFIG = {
    "DINO_DIR": Path("/dino/dino_features_output"),
    "MEDSAM_DIR": Path("/medsam_masks/medsam_mask_2"),
    "CT_DIR": Path("/dino/dino_prepared_samples_final"),
    "GT_DIR": Path("/medsam_masks/3d_ground_truth"),
  
    "BATCH_SIZE": 8,
    "LR": 0.000217,                
    "WEIGHT_DECAY": 5.31e-5,       
    "TVERSKY_ALPHA": 0.45,         
    "TVERSKY_BETA": 0.75,          
    "LOSS_WEIGHT_TVERSKY": 0.45,  
    "LOSS_WEIGHT_BCE": 0.55,       
    
    "EPOCHS": 100, 
    "DEVICE": "cuda:1" if torch.cuda.is_available() else "cpu",
    "NUM_WORKERS": 4,
    "CHECKPOINT_DIR": "checkpoints_final_optimized", 
    "INPUT_CHANNELS": 12, 
    "PCA_COMPONENTS": 10  
}

os.makedirs(CONFIG["CHECKPOINT_DIR"], exist_ok=True)


class EarlyStopping:
    def __init__(self, patience=15, min_delta=0.0001, path='checkpoint.pth'):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.path = path

    def __call__(self, val_score, model):
        if self.best_score is None:
            self.best_score = val_score
            self.save_checkpoint(val_score, model)
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            print(f'🛑 EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = val_score
            self.save_checkpoint(val_score, model)
            self.counter = 0

    def save_checkpoint(self, val_score, model):
        torch.save(model.state_dict(), self.path)
        print(f'Validation Dice improved ({val_score:.4f}). Model saved.')

class TumorRefinementDataset(Dataset):
    def __init__(self, dino_dir, medsam_dir, ct_dir, gt_dir, is_train=True):
        self.samples = []
        self.is_train = is_train
        print(f"Scanning for samples in {gt_dir}...")
        for sample_folder in os.listdir(gt_dir):
            gt_sample_path = gt_dir / sample_folder
            if not gt_sample_path.is_dir(): continue
            if not (medsam_dir / sample_folder).exists(): continue
            patient_id = sample_folder.split("_k")[0] if "_k" in sample_folder else sample_folder
            for fname in os.listdir(gt_sample_path):
                if fname.endswith(".png"):
                    try:
                        slice_idx = int(fname.split('.')[0])
                        std_name_pt = f"{str(slice_idx).zfill(3)}.pt"
                        std_name_png = f"{str(slice_idx).zfill(3)}.png"
                        paths = {
                            "dino": dino_dir / sample_folder / std_name_pt,
                            "medsam": medsam_dir / sample_folder / std_name_png,
                            "ct": ct_dir / sample_folder / std_name_png,
                            "gt": gt_sample_path / fname,
                            "patient_id": patient_id
                        }
                        if all(p.exists() for k, p in paths.items() if k != "patient_id"):
                            self.samples.append(paths)
                    except: continue

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        paths = self.samples[idx]
        try:
            dino_feat = torch.load(paths['dino']).float()[:CONFIG["PCA_COMPONENTS"]]
            if dino_feat.std() > 0: dino_feat = (dino_feat - dino_feat.mean()) / (dino_feat.std() + 1e-6)
            _, h, w = dino_feat.shape
            target_h, target_w = h, w
        except: return torch.zeros(12, 224, 224), torch.zeros(1, 224, 224), paths['patient_id']
        
        ct_pil = Image.open(paths['ct']).convert("L").resize((target_w, target_h), Image.BILINEAR)
        ct_tensor = torch.from_numpy(np.array(ct_pil) / 255.0).float().unsqueeze(0)
        medsam_pil = Image.open(paths['medsam']).convert("L").resize((target_w, target_h), Image.NEAREST)
        medsam_tensor = torch.from_numpy(np.array(medsam_pil) / 255.0).float().unsqueeze(0)
        gt_pil = Image.open(paths['gt']).convert("L").resize((target_w, target_h), Image.NEAREST)
        gt_tensor = torch.from_numpy(np.array(gt_pil) / 255.0).float().unsqueeze(0)
        gt_tensor = (gt_tensor > 0.5).float() 

        if self.is_train:
            if random.random() > 0.5: 
                dino_feat = TF.hflip(dino_feat); medsam_tensor = TF.hflip(medsam_tensor); ct_tensor = TF.hflip(ct_tensor); gt_tensor = TF.hflip(gt_tensor)
            if random.random() > 0.5: 
                dino_feat = TF.vflip(dino_feat); medsam_tensor = TF.vflip(medsam_tensor); ct_tensor = TF.vflip(ct_tensor); gt_tensor = TF.vflip(gt_tensor)
            if random.random() > 0.5: 
                angle = random.randint(-15, 15)
                dino_feat = TF.rotate(dino_feat, angle); medsam_tensor = TF.rotate(medsam_tensor, angle); ct_tensor = TF.rotate(ct_tensor, angle); gt_tensor = TF.rotate(gt_tensor, angle)
            if random.random() > 0.5:
                ct_tensor = TF.gaussian_blur(ct_tensor, kernel_size=3)
            if random.random() > 0.5:
                noise = torch.randn_like(ct_tensor) * 0.02
                ct_tensor = ct_tensor + noise

        input_tensor = torch.cat([dino_feat, medsam_tensor, ct_tensor], dim=0)
        return input_tensor, gt_tensor, paths['patient_id']

def get_patient_split_indices(dataset, train_ratio=0.8):
    patient_map = defaultdict(list)
    for idx, sample in enumerate(dataset.samples):
        patient_map[sample['patient_id']].append(idx)
    patient_ids = list(patient_map.keys())
    random.seed(42); random.shuffle(patient_ids)
    split_idx = int(len(patient_ids) * train_ratio)
    train_indices = []; val_indices = []
    for pid in patient_ids[:split_idx]: train_indices.extend(patient_map[pid])
    for pid in patient_ids[split_idx:]: val_indices.extend(patient_map[pid])
    return train_indices, val_indices


class ResBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c); self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c); self.shortcut = nn.Sequential()
        if stride != 1 or in_c != out_c: self.shortcut = nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm2d(out_c))
    def forward(self, x): return self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x))))) + self.shortcut(x))

class ResUNet(nn.Module):
    def __init__(self, in_channels=12, out_channels=1):
        super().__init__()
        self.start = nn.Sequential(nn.Conv2d(in_channels, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        self.down1 = ResBlock(64, 128, stride=2); self.down2 = ResBlock(128, 256, stride=2)
        self.down3 = ResBlock(256, 512, stride=2); self.bridge = ResBlock(512, 1024, stride=2)
        self.dropout = nn.Dropout2d(p=0.3)
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, 2); self.dec4 = ResBlock(1024, 512)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, 2); self.dec3 = ResBlock(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, 2); self.dec2 = ResBlock(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, 2); self.dec1 = ResBlock(128, 64)
        self.final = nn.Conv2d(64, out_channels, 1)
    def forward(self, x):
        x1 = self.start(x); x2 = self.down1(x1); x3 = self.down2(x2); x4 = self.down3(x3); x5 = self.bridge(x4)
        x5 = self.dropout(x5)
        d4 = self.dec4(torch.cat([self.up4(x5), x4], dim=1)); d3 = self.dec3(torch.cat([self.up3(d4), x3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), x2], dim=1)); d1 = self.dec1(torch.cat([self.up1(d2), x1], dim=1))
        return self.final(d1)


class TverskyLoss(nn.Module):
    def __init__(self, alpha, beta, smooth=1):
        super().__init__()
        self.alpha = alpha; self.beta = beta; self.smooth = smooth
    def forward(self, logits, targets):
        probs = torch.sigmoid(logits).view(-1); targets = targets.view(-1)
        TP = (probs * targets).sum(); FP = ((1 - targets) * probs).sum(); FN = (targets * (1 - probs)).sum()
        return 1 - (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)

def save_worst_patient_visuals(patient_images, patient_dices, epoch, save_dir):
    if not patient_dices: return
    # Sort to find worst patient
    sorted_patients = sorted(patient_dices.items(), key=lambda x: x[1])
    worst_pid, worst_dice = sorted_patients[0]
    
    images_list = patient_images.get(worst_pid, [])
    if not images_list: return
    
    num_slices = len(images_list)
    if num_slices > 10: 
        indices = np.linspace(0, num_slices-1, 10, dtype=int)
        images_list = [images_list[i] for i in indices]
        num_slices = 10
        
    fig, axes = plt.subplots(num_slices, 4, figsize=(16, 4 * num_slices))
    if num_slices == 1: axes = np.expand_dims(axes, axis=0)
    
    fig.suptitle(f"WORST SAMPLE: Patient {worst_pid} | 3D Dice: {worst_dice:.4f}", fontsize=16, y=1.002)
    
    for i, (ct, init_mask, pred, gt) in enumerate(images_list):
        axes[i, 0].imshow(ct, cmap='gray'); axes[i, 0].set_title("CT"); axes[i, 0].axis('off')
        axes[i, 1].imshow(ct, cmap='gray'); axes[i, 1].contour(init_mask, colors='red'); axes[i, 1].set_title("MedSAM"); axes[i, 1].axis('off')
        axes[i, 2].imshow(ct, cmap='gray'); 
        if pred.sum()>0: axes[i, 2].contour(pred, colors='cyan')
        axes[i, 2].set_title("Refined"); axes[i, 2].axis('off')
        axes[i, 3].imshow(ct, cmap='gray'); 
        if gt.sum()>0: axes[i, 3].contour(gt, colors='green')
        axes[i, 3].set_title("GT"); axes[i, 3].axis('off')
        
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"worst_epoch_{epoch}_patient_{worst_pid}.png"), bbox_inches='tight')
    plt.close()


def train():
    full_ds = TumorRefinementDataset(CONFIG["DINO_DIR"], CONFIG["MEDSAM_DIR"], CONFIG["CT_DIR"], CONFIG["GT_DIR"], is_train=True)
    if len(full_ds) == 0: return
    train_idx, val_idx = get_patient_split_indices(full_ds, 0.8)
    train_loader = DataLoader(Subset(full_ds, train_idx), batch_size=CONFIG["BATCH_SIZE"], shuffle=True, num_workers=CONFIG["NUM_WORKERS"])
    val_loader = DataLoader(Subset(full_ds, val_idx), batch_size=CONFIG["BATCH_SIZE"], shuffle=False, num_workers=CONFIG["NUM_WORKERS"])
    
    model = ResUNet(in_channels=CONFIG["INPUT_CHANNELS"]).to(CONFIG["DEVICE"])
    
    # 1. OPTIMIZER with Best Params
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG["LR"], weight_decay=CONFIG["WEIGHT_DECAY"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5, verbose=True)
    
    # 2. LOSS with Best Params
    criterion_tversky = TverskyLoss(alpha=CONFIG["TVERSKY_ALPHA"], beta=CONFIG["TVERSKY_BETA"])
    criterion_bce = nn.BCEWithLogitsLoss()
    
    # 3. EARLY STOPPING
    early_stopper = EarlyStopping(patience=15, min_delta=0.0001, path=os.path.join(CONFIG["CHECKPOINT_DIR"], "best_model_3d.pth"))
    
    print(f"\nStarting Optimized Training on {CONFIG['DEVICE']}")
    
    for epoch in range(CONFIG["EPOCHS"]):
        model.train()
        train_loss = 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        
        for inputs, targets, _ in loop:
            inputs, targets = inputs.to(CONFIG["DEVICE"]), targets.to(CONFIG["DEVICE"])
            current_mask = inputs[:, 10:11, :, :] # Start with MedSAM mask
            
            # Iterative Refinement (3 Loops as before)
            for i in range(3):
                optimizer.zero_grad()
                
                # Input: DINO + Mask + CT
                inp = torch.cat([inputs[:, 0:10], current_mask, inputs[:, 11:]], dim=1)
                logits = model(inp)
                current_mask = torch.sigmoid(logits) # Update for next iter
                
                # Weighted Loss
                loss = CONFIG["LOSS_WEIGHT_TVERSKY"] * criterion_tversky(logits, targets) + \
                       CONFIG["LOSS_WEIGHT_BCE"] * criterion_bce(logits, targets)
                
                loss.backward()
                optimizer.step()
                current_mask = current_mask.detach()
                
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())
        
        # --- VALIDATION ---
        model.eval()
        patient_stats = defaultdict(lambda: {'inter': 0.0, 'union': 0.0})
        patient_images = defaultdict(list)
        
        with torch.no_grad():
            for inputs, targets, patient_ids in val_loader:
                inputs, targets = inputs.to(CONFIG["DEVICE"]), targets.to(CONFIG["DEVICE"])
                current_mask = inputs[:, 10:11, :, :].clone()
                init_mask = current_mask.clone() # Save for viz
                
                # Inference Loop
                for _ in range(3):
                    inp = torch.cat([inputs[:, 0:10], current_mask, inputs[:, 11:]], dim=1)
                    logits = model(inp)
                    current_mask = torch.sigmoid(logits)
                
                preds_bin = (current_mask > 0.5).float()
                
                # Metric Accumulation
                preds_np = preds_bin.cpu().numpy()
                targets_np = targets.cpu().numpy()
                ct_np = inputs[:, 11, :, :].cpu().numpy()
                init_mask_np = init_mask.cpu().numpy()
                
                batch_size_curr = len(patient_ids)
                for i in range(batch_size_curr):
                    pid = patient_ids[i]
                    inter = (preds_np[i, 0] * targets_np[i, 0]).sum()
                    union = preds_np[i, 0].sum() + targets_np[i, 0].sum()
                    patient_stats[pid]['inter'] += inter
                    patient_stats[pid]['union'] += union
                    
                    if targets_np[i, 0].sum() > 0:
                        patient_images[pid].append((
                            ct_np[i], 
                            init_mask_np[i, 0], 
                            preds_np[i, 0], 
                            targets_np[i, 0]
                        ))

        # Calculate 3D Dice per patient
        patient_dices = {}
        for pid, stats in patient_stats.items():
            if stats['union'] > 0:
                patient_dices[pid] = (2.0 * stats['inter']) / (stats['union'] + 1e-5)
            else:
                patient_dices[pid] = 0.0
                
        avg_3d_dice = np.mean(list(patient_dices.values())) if patient_dices else 0.0
        
        print(f"📊 Epoch {epoch+1}: Train Loss: {train_loss/len(train_loader):.4f} | 3D Dice: {avg_3d_dice:.4f}")
        
        # Step Scheduler
        scheduler.step(avg_3d_dice)
        
        # Save Visuals
        save_worst_patient_visuals(patient_images, patient_dices, epoch+1, CONFIG["CHECKPOINT_DIR"])
        
        # Early Stopping Check & Save Best
        early_stopper(avg_3d_dice, model)
        if early_stopper.early_stop:
            print("🛑 Early stopping triggered!")
            break
            
        # Save Last
        torch.save(model.state_dict(), os.path.join(CONFIG["CHECKPOINT_DIR"], "last_model.pth"))

if __name__ == "__main__":
    train()