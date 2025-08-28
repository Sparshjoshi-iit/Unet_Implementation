import os
from PIL import Image
from torch.utils.data import Dataset
import numpy as np

class SegmentationDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        
        # Get a list of all sample IDs (the subfolder names)
        self.sample_ids = [name for name in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, name))]

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, index):
        sample_id = self.sample_ids[index]
        sample_path = os.path.join(self.data_dir, sample_id)
        
        # === Load Image ===
        img_path = os.path.join(sample_path, "images", f"{sample_id}.png")
        image = np.array(Image.open(img_path).convert("RGB"))

        # === Load and Combine Masks ===
        mask_dir = os.path.join(sample_path, "masks")
        mask_files = os.listdir(mask_dir)
        
        # Initialize an empty mask of the same size as the image
        combined_mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.float32)
        
        for mask_file in mask_files:
            mask_path = os.path.join(mask_dir, mask_file)
            mask = np.array(Image.open(mask_path).convert("L"))
            # Add the individual mask to the combined mask
            combined_mask = np.maximum(combined_mask, mask)
        
        # Normalize mask to be 0 or 1
        combined_mask[combined_mask > 0] = 1.0
        
        # === Apply Transforms ===
        if self.transform is not None:
            augmentations = self.transform(image=image, mask=combined_mask)
            image = augmentations["image"]
            mask = augmentations["mask"]
            # Add a channel dimension to the mask
            mask = mask.unsqueeze(0)

        return image, mask