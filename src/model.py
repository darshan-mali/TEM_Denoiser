import torch.nn as nn


class DenoiseCNN(nn.Module):
    """
    Simple CNN denoiser (DnCNN-style).
    Predicts the noise residual and subtracts it from the input.
    """

    def __init__(self, num_layers=7, num_filters=64):
        super().__init__()

        layers = []

        # First layer
        layers.append(nn.Conv2d(1, num_filters, 3, padding=1))
        layers.append(nn.BatchNorm2d(num_filters))
        layers.append(nn.ReLU(inplace=True))

        # Middle layers
        for _ in range(num_layers - 2):
            layers.append(nn.Conv2d(num_filters, num_filters, 3, padding=1))
            layers.append(nn.BatchNorm2d(num_filters))
            layers.append(nn.ReLU(inplace=True))

        # Final layer (no Batch Normalization, no ReLU)
        layers.append(nn.Conv2d(num_filters, 1, 3, padding=1))

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        noise = self.net(x)
        return x - noise  # residual learning