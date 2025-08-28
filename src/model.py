import torch
import torch.nn as nn
import torchvision.transforms.functional as TF

# Utility for center cropping
def crop_tensor(tensor, target_tensor):
    _, _, h, w = target_tensor.shape
    return TF.center_crop(tensor, [h, w])

# Double Convolution Block (valid convs)
class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=0, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

# Modified U-Net with valid convs
class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        super(UNet, self).__init__()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Downward path
        for feature in features:
            self.downs.append(DoubleConv(in_channels, feature))
            in_channels = feature

        # Upward path
        for feature in reversed(features):
            self.ups.append(
                nn.ConvTranspose2d(
                    feature * 2, feature, kernel_size=2, stride=2
                )
            )
            self.ups.append(DoubleConv(feature * 2, feature))

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        skip_connections = []

        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)  # Transpose conv
            skip_connection = skip_connections[idx // 2]

            #  Because valid convs shrink size, we crop the encoder output
            if x.shape != skip_connection.shape:
                skip_connection = crop_tensor(skip_connection, x)

            x = torch.cat((skip_connection, x), dim=1)
            x = self.ups[idx + 1](x)  # DoubleConv

        return self.final_conv(x)

def tile_predict(model, image, tile_size=256, overlap=32, device="cuda"):
    """
    Predict on large images using tiling strategy.

    Args:
        model: trained UNet model
        image: input tensor [1, C, H, W]
        tile_size: tile height/width
        overlap: overlap between tiles
        device: "cuda" or "cpu"
    Returns:
        Predicted full-size mask
    """
    model.eval()
    _, c, h, w = image.shape
    stride = tile_size - overlap

    output = torch.zeros((1, 1, h, w), device=device)
    weight = torch.zeros((1, 1, h, w), device=device)

    for y in range(0, h, stride):
        for x in range(0, w, stride):
            y1, x1 = y, x
            y2, x2 = min(y1 + tile_size, h), min(x1 + tile_size, w)

            tile = image[:, :, y1:y2, x1:x2]
            pad_bottom = tile_size - tile.shape[2]
            pad_right = tile_size - tile.shape[3]

            tile = TF.pad(tile, padding=(0, pad_right, 0, pad_bottom), padding_mode='reflect')

            with torch.no_grad():
                pred = model(tile.to(device))
                pred = torch.sigmoid(pred)
                pred = pred[:, :, :y2 - y1, :x2 - x1]

            output[:, :, y1:y2, x1:x2] += pred
            weight[:, :, y1:y2, x1:x2] += 1.0

    return output / weight
