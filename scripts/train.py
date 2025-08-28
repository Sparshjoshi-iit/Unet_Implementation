import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torchvision.transforms.functional as TF

# Import from our source files
from src.model import UNet
from src.data_loader import SegmentationDataset
from src.utils import (
    save_checkpoint,
    load_checkpoint,
    check_accuracy,
    save_predictions_as_imgs,
)

def train_one_epoch(loader, model, optimizer, loss_fn, device):
    """Trains the model for one epoch without any mixed precision."""
    loop = tqdm(loader, leave=True)

    for data, targets in loop:
        data = data.to(device=device)
        targets = targets.float().to(device=device)

        # Forward pass
        predictions = model(data)
        targets = TF.center_crop(targets, predictions.shape[2:])
        
        loss = loss_fn(predictions, targets)

        # Standard backward pass (no scaler)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loop.set_postfix(loss=loss.item())

def main():
    """Main function to run the training pipeline."""
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    # Data augmentations
    train_transform = A.Compose([
        A.Resize(height=config["IMAGE_HEIGHT"], width=config["IMAGE_WIDTH"]),
        A.Rotate(limit=35, p=0.7),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.Normalize(mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0], max_pixel_value=255.0),
        ToTensorV2(),
    ])
    val_transform = A.Compose([
        A.Resize(height=config["IMAGE_HEIGHT"], width=config["IMAGE_WIDTH"]),
        A.Normalize(mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0], max_pixel_value=255.0),
        ToTensorV2(),
    ])

    # Datasets and DataLoaders
    train_dataset = SegmentationDataset(data_dir=config["TRAIN_DATA_PATH"], transform=train_transform)
    val_dataset = SegmentationDataset(data_dir=config["VAL_DATA_PATH"], transform=val_transform)
    
    train_loader = DataLoader(
        train_dataset, batch_size=config["BATCH_SIZE"], shuffle=True,
        num_workers=config["NUM_WORKERS"], pin_memory=config["PIN_MEMORY"],
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config["BATCH_SIZE"], shuffle=False,
        num_workers=config["NUM_WORKERS"], pin_memory=config["PIN_MEMORY"],
    )

    # Model, Loss, Optimizer
    device = "cuda" if torch.cuda.is_available() and config["DEVICE"] == "cuda" else "cpu"
    print(f"Using device: {device}")
    model = UNet(in_channels=3, out_channels=1).to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=config["LEARNING_RATE"])
    
    # Optional: Load model
    if config["LOAD_MODEL"]:
        load_checkpoint(torch.load(config["MODEL_PATH"]), model, optimizer)

    # Main training loop
    best_dice_score = -1.0
    for epoch in range(config["NUM_EPOCHS"]):
        print(f"\n--- Epoch {epoch+1}/{config['NUM_EPOCHS']} ---")
        
        # Call the simplified training function
        train_one_epoch(train_loader, model, optimizer, loss_fn, device)
        
        # Check validation accuracy
        dice_score = check_accuracy(val_loader, model, device=device)

        # Save model if it's the best one yet
        if dice_score > best_dice_score:
            best_dice_score = dice_score
            checkpoint = {"state_dict": model.state_dict(), "optimizer": optimizer.state_dict()}
            save_checkpoint(checkpoint, filename=config["MODEL_PATH"])
            
            # Save some example predictions
            save_predictions_as_imgs(val_loader, model, device=device)

if __name__ == "__main__":
    main()