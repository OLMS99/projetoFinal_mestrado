import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt
import glob
from tqdm import tqdm
import json


# ── 1. Configuration ──────────────────────────────────────────
CONFIG = {
    "num_classes": 100,        # MiniImageNet has 100 classes
    "image_size": 84,          # Standard MiniImageNet resolution
    "batch_size": 32,
    "num_epochs": 30,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "num_workers": 4,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "data_dir": "./miniimagenet",
    "save_path": "segmentation_model.pth",
}


# ── 2. Dataset Class ──────────────────────────────────────────
class MiniImageSegmentationDataset(Dataset):
    """
    Dataset loader for MiniImageNet-style segmentation.
    
    Expected folder structure:
        data_dir/
        ├── train/
        │   ├── class_0/
        │   │   ├── img_001.png (RGB image)
        │   │   └── mask_001.png (grayscale mask, 0=background, class_id=foreground)
        │   ├── class_1/
        │   └── ...
        ├── val/
        └── test/
    
    Masks should be single-channel PNG where each pixel value
    corresponds to a class label (0 = background).
    """

    def __init__(self, root_dir, split="train", transform=None):
        self.root_dir = os.path.join(root_dir, split)
        self.transform = transform
        self.images = []
        self.masks = []
        self.classes = []

        # Collect all class directories
        class_dirs = sorted([
            d for d in os.listdir(self.root_dir)
            if os.path.isdir(os.path.join(self.root_dir, d))
        ])
        self.classes = class_dirs
        self.num_classes = len(class_dirs)

        # Collect image-mask pairs
        for class_idx, class_name in enumerate(class_dirs):
            class_path = os.path.join(self.root_dir, class_name)
            img_files = sorted(glob.glob(os.path.join(class_path, "*.png")))
            for img_path in img_files:
                base_name = os.path.splitext(os.path.basename(img_path))[0]
                mask_path = os.path.join(class_path, f"{base_name}_mask.png")
                if os.path.exists(mask_path):
                    self.images.append(img_path)
                    self.masks.append(mask_path)

        print(f"[{split}] Loaded {len(self.images)} image-mask pairs "
              f"from {self.num_classes} classes")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = Image.open(self.images[idx]).convert("RGB")
        mask = Image.open(self.masks[idx]).convert("L")  # grayscale

        # Resize to standard size
        image = image.resize((CONFIG["image_size"], CONFIG["image_size"]),
                             Image.BILINEAR)
        mask = mask.resize((CONFIG["image_size"], CONFIG["image_size"]),
                           Image.NEAREST)

        if self.transform:
            # Apply same geometric transforms to both
            image = self.transform(image)
            # Convert mask to tensor (class indices)
            mask_tensor = torch.from_numpy(np.array(mask)).long()
        else:
            image = T.ToTensor()(image)
            mask_tensor = torch.from_numpy(np.array(mask)).long()

        return image, mask_tensor


# ── 3. Data Transforms ────────────────────────────────────────
def get_transforms(split="train"):
    """Data augmentation for training, light transforms for val/test."""
    if split == "train":
        return T.Compose([
            T.Resize((CONFIG["image_size"], CONFIG["image_size"])),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.3),
            T.RandomRotation(degrees=15),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),  # ImageNet stats
        ])
    else:
        return T.Compose([
            T.Resize((CONFIG["image_size"], CONFIG["image_size"])),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])


# ── 4. Segmentation Model (U-Net Style) ───────────────────────
class ConvBlock(nn.Module):
    """Double convolution block with batch norm and dropout."""
    def __init__(self, in_channels, out_channels, dropout=0.1):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class MiniUNet(nn.Module):
    """
    U-Net style encoder-decoder for multi-class segmentation.
    
    Architecture:
        Encoder (downsampling): 64 -> 128 -> 256 -> 512
        Bottleneck:             512 -> 1024
        Decoder (upsampling):   512 -> 256 -> 128 -> 64
        Output:                 64 -> num_classes
    """

    def __init__(self, num_classes=CONFIG["num_classes"], pretrained=True):
        super(MiniUNet, self).__init__()

        # Encoder
        self.enc1 = ConvBlock(3, 64)
        self.enc2 = ConvBlock(64, 128)
        self.enc3 = ConvBlock(128, 256)
        self.enc4 = ConvBlock(256, 512)

        # Bottleneck
        self.bottleneck = ConvBlock(512, 1024)

        # Max pooling
        self.pool = nn.MaxPool2d(2)

        # Decoder
        self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec4 = ConvBlock(1024, 512)

        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = ConvBlock(512, 256)

        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = ConvBlock(256, 128)

        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = ConvBlock(128, 64)

        # Output layer
        self.out_conv = nn.Conv2d(64, num_classes, 1)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # ── Encoder ──
        e1 = self.enc1(x)       # [B, 64, 84, 84]
        e2 = self.enc2(self.pool(e1))   # [B, 128, 42, 42]
        e3 = self.enc3(self.pool(e2))   # [B, 256, 21, 21]
        e4 = self.enc4(self.pool(e3))   # [B, 512, 10, 10]

        # ── Bottleneck ──
        bottleneck = self.bottleneck(self.pool(e4))  # [B, 1024, 5, 5]

        # ── Decoder (with skip connections) ──
        d4 = self.up4(bottleneck)           # [B, 512, 10, 10]
        d4 = torch.cat([d4, e4], dim=1)     # skip connection
        d4 = self.dec4(d4)                  # [B, 512, 10, 10]

        d3 = self.up3(d4)                   # [B, 256, 21, 21]
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)                  # [B, 256, 21, 21]

        d2 = self.up2(d3)                   # [B, 128, 42, 42]
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)                  # [B, 128, 42, 42]

        d1 = self.up1(d2)                   # [B, 64, 84, 84]
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)                  # [B, 64, 84, 84]

        # ── Output ──
        logits = self.out_conv(d1)          # [B, num_classes, 84, 84]
        return logits


# ── 5. Loss Function (Cross-Entropy + Dice) ───────────────────
class DiceLoss(nn.Module):
    """Dice coefficient loss for segmentation."""
    def __init__(self, num_classes, smooth=1.0):
        super(DiceLoss, self).__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits, targets):
        probs = torch.softmax(logits, dim=1)
        targets_one_hot = nn.functional.one_hot(
            targets, num_classes=self.num_classes
        ).permute(0, 3, 1, 2).float()

        dice_sum = 0.0
        for c in range(self.num_classes):
            p = probs[:, c]
            t = targets_one_hot[:, c]
            intersection = (p * t).sum()
            dice_sum += (2.0 * intersection + self.smooth) / (
                p.sum() + t.sum() + self.smooth
            )

        return 1.0 - dice_sum / self.num_classes


class CombinedLoss(nn.Module):
    """Combines CrossEntropy and Dice loss."""
    def __init__(self, num_classes, ce_weight=1.0, dice_weight=0.5):
        super(CombinedLoss, self).__init__()
        self.ce = nn.CrossEntropyLoss()
        self.dice = DiceLoss(num_classes)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        return (self.ce_weight * self.ce(logits, targets) +
                self.dice_weight * self.dice(logits, targets))


# ── 6. Training Utilities ─────────────────────────────────────
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    """Single training epoch."""
    model.train()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    for images, masks in tqdm(dataloader, desc="Training", leave=False):
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        # Collect predictions for metrics
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.append(preds.flatten())
        all_targets.append(masks.cpu().numpy().flatten())

    avg_loss = total_loss / len(dataloader.dataset)
    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    # Use sklearn metrics on flattened arrays
    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds, average="weighted", zero_division=0)

    return avg_loss, acc, f1


def validate(model, dataloader, criterion, device):
    """Single validation epoch."""
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc="Validating", leave=False):
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)

            total_loss += loss.item() * images.size(0)

            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.append(preds.flatten())
            all_targets.append(masks.cpu().numpy().flatten())

    avg_loss = total_loss / len(dataloader.dataset)
    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_targets, average="weighted", zero_division=0)
    f1 = f1_score(all_targets, all_preds, average="weighted", zero_division=0)

    return avg_loss, acc, f1


# ── 7. Main Training Loop ─────────────────────────────────────
def main_training_loop():
    device = CONFIG["device"]
    print(f"Using device: {device}")

    # ── Create datasets ──
    train_dataset = MiniImageSegmentationDataset(
        CONFIG["data_dir"], split="train", transform=get_transforms("train")
    )
    val_dataset = MiniImageSegmentationDataset(
        CONFIG["data_dir"], split="val", transform=get_transforms("val")
    )

    # ── Create dataloaders ──
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=CONFIG["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        pin_memory=True,
    )

    # ── Create model ──
    model = MiniUNet(num_classes=CONFIG["num_classes"]).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,}")
    print(model)

    # ── Loss, optimizer, scheduler ──
    criterion = CombinedLoss(num_classes=CONFIG["num_classes"])
    optimizer = optim.AdamW(
        model.parameters(),
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CONFIG["num_epochs"]
    )

    # ── Training loop ──
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}
    best_val_f1 = 0.0

    for epoch in range(1, CONFIG["num_epochs"] + 1):
        print(f"\n{'='*60}")
        print(f"Epoch [{epoch}/{CONFIG['num_epochs']}]")
        print(f"{'='*60}")

        train_loss, train_acc, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc, val_f1 = validate(
            model, val_loader, criterion, device
        )

        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)

        print(f"  Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f}  F1: {train_f1:.4f}")
        print(f"  Val   Loss: {val_loss:.4f}  Acc: {val_acc:.4f}  F1: {val_f1:.4f}")

        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_f1": val_f1,
                "config": CONFIG,
            }, CONFIG["save_path"])
            print(f"  *** Saved best model (F1={val_f1:.4f}) ***")

    # ── Save history ──
    with open("training_history.json", "w") as f:
        json.dump({k: [float(x) for x in v] for k, v in history.items()}, f)

    return model, history


# ── 8. Evaluation & Visualization ─────────────────────────────
def evaluate(model, test_loader, device, class_names=None):
    """Full evaluation with sklearn metrics and visualization."""
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.append(preds.flatten())
            all_targets.append(masks.numpy().flatten())

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    # ── sklearn metrics ──
    print("\n" + "=" * 60)
    print("TEST SET METRICS")
    print("=" * 60)
    print(f"Overall Accuracy: {accuracy_score(all_targets, all_preds):.4f}")
    print(f"Weighted F1 Score: {f1_score(all_targets, all_preds, average='weighted', zero_division=0):.4f}")
    print(f"Macro F1 Score:    {f1_score(all_targets, all_preds, average='macro', zero_division=0):.4f}")
    print()
    print("Per-class Report:")
    if class_names:
        print(classification_report(all_targets, all_preds, target_names=class_names))
    else:
        print(classification_report(all_targets, all_preds))

    print("Confusion Matrix (first 10x10):")
    cm = confusion_matrix(all_targets, all_preds)
    print(cm[:10, :10])

    return all_preds, all_targets


def plot_training_history(history):
    """Plot training curves."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].plot(history["train_loss"], label="Train Loss")
    axes[0, 0].plot(history["val_loss"], label="Val Loss")
    axes[0, 0].set_title("Loss Curves")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(history["val_acc"], label="Val Accuracy", color="green")
    axes[0, 1].set_title("Validation Accuracy")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Accuracy")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(history["val_f1"], label="Val F1 Score", color="purple")
    axes[1, 0].set_title("Validation F1 Score")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("F1 Score")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Rolling average of val F1 for smoother curve
    window = min(10, len(history["val_f1"]))
    if len(history["val_f1"]) > window:
        rolling = np.convolve(history["val_f1"], np.ones(window)/window, mode="valid")
        epochs_range = range(window, len(history["val_f1"]) + 1)
        axes[1, 1].plot(epochs_range, rolling, label=f"Rolling F1 (win={window})")
    axes[1, 1].set_title("Smoothed Validation F1")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("F1 Score")
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("segmentation_training.png", dpi=150)
    plt.show()


def visualize_predictions(model, test_loader, device, num_samples=4):
    """Visualize sample predictions vs ground truth."""
    model.eval()
    sample_images = []
    sample_preds = []
    sample_masks = []

    with torch.no_grad():
        for images, masks in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu()
            break

    for i in range(min(num_samples, len(test_loader.dataset))):
        sample_images.append(test_loader.dataset[i][0].numpy())
        sample_preds.append(test_loader.dataset[i][1].numpy())
        sample_masks_raw = test_loader.dataset[i][1]  # raw mask from dataset
        # Re-fetch raw mask
        img, mask = test_loader.dataset[i]
        sample_masks.append(mask.numpy())

    fig, axes = plt.subplots(num_samples, 3, figsize=(12, num_samples * 3))
    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for i in range(num_samples):
        img = np.transpose(sample_images[i], (1, 2, 0))
        # Denormalize
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img = img * std + mean
        img = np.clip(img, 0, 1)

        axes[i, 0].imshow(img)
        axes[i, 0].set_title("Input Image")
        axes[i, 0].axis("off")

        axes[i, 1].imshow(sample_preds[i], cmap="tab20")
        axes[i, 1].set_title("Predicted Mask")
        axes[i, 1].axis("off")

        axes[i, 2].imshow(sample_masks[i], cmap="tab20")
        axes[i, 2].set_title("Ground Truth")
        axes[i, 2].axis("off")

    plt.tight_layout()
    plt.savefig("segmentation_predictions.png", dpi=150)
    plt.show()


# ── 9. Inference Helper ───────────────────────────────────────
def predict_image(model, image_path, device):
    """Predict segmentation mask for a single image."""
    model.eval()
    transform = get_transforms("val")
    image = Image.open(image_path).convert("RGB")
    original_size = image.size

    # Resize for model
    image_small = image.resize((CONFIG["image_size"], CONFIG["image_size"]))
    tensor = transform(image_small).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        pred = output.argmax(dim=1)[0].cpu().numpy()

    # Resize back to original size
    pred_resized = Image.fromarray(pred.astype(np.uint8)).resize(
        original_size, Image.NEAREST
    )
    return pred_resized


# ── 10. Entry Point ───────────────────────────────────────────
def create_test_subject():
    # Train
    model, history = main_training_loop()

    # Plot training curves
    plot_training_history(history)

    # Evaluate on test set
    test_loader = DataLoader(
        MiniImageSegmentationDataset(
            CONFIG["data_dir"], split="test", transform=get_transforms("val")
        ),
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
    )

    all_preds, all_targets = evaluate(
        model, test_loader, CONFIG["device"]
    )

    # Visualize predictions
    visualize_predictions(model, test_loader, CONFIG["device"])

    # Test single-image inference
    # sample_pred = predict_image(model, "sample_image.jpg", CONFIG["device"])
    # sample_pred.save("prediction_mask.png")