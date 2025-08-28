import torch
import torchvision
from torch.utils.data import DataLoader

def save_checkpoint(state, filename="my_checkpoint.pth"):
    """Saves the current model checkpoint."""
    print("=> Saving checkpoint")
    torch.save(state, filename)

def load_checkpoint(checkpoint, model, optimizer):
    """Loads a model checkpoint."""
    print("=> Loading checkpoint")
    model.load_state_dict(checkpoint["state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer"])

def check_accuracy(loader: DataLoader, model: torch.nn.Module, device: str):
    """Checks accuracy and Dice score on a validation set."""
    num_correct = 0
    num_pixels = 0
    dice_score = 0
    model.eval() # Set model to evaluation mode

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device).unsqueeze(1) # Ensure target has channel dimension
            
            # Use sigmoid and threshold for predictions
            preds = torch.sigmoid(model(x))
            preds = (preds > 0.5).float()
            
            # Calculate pixel accuracy
            num_correct += (preds == y).sum()
            num_pixels += torch.numel(preds)
            
            # Calculate Dice score
            dice_score += (2 * (preds * y).sum()) / (
                (preds + y).sum() + 1e-8
            )

    accuracy = num_correct / num_pixels * 100
    avg_dice_score = dice_score / len(loader)
    
    print(
        f"Validation -> "
        f"Accuracy: {accuracy:.2f}% | "
        f"Dice Score: {avg_dice_score:.4f}"
    )
    
    model.train() # Set model back to training mode
    return avg_dice_score

def save_predictions_as_imgs(loader, model, folder="saved_images/", device="cuda"):
    """Saves a batch of predictions and ground truths as images."""
    model.eval()
    
    # Get one batch from the loader
    x, y = next(iter(loader))
    x = x.to(device=device)
    y = y.to(device).unsqueeze(1)

    with torch.no_grad():
        preds = torch.sigmoid(model(x))
        preds = (preds > 0.5).float()

    # Save the batch
    torchvision.utils.save_image(preds, f"{folder}/predictions.png")
    torchvision.utils.save_image(y, f"{folder}/ground_truths.png")
    
    model.train()