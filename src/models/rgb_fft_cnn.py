import torch
import torch.nn as nn


class ConvBranch(nn.Module):
    def __init__(self, in_channels=3, out_dim=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, out_dim),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.head(x)
        return x


class RGBFFTBranchCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()

        self.rgb_branch = ConvBranch(in_channels=3, out_dim=128)
        self.fft_branch = ConvBranch(in_channels=3, out_dim=128)

        self.classifier = nn.Sequential(
            nn.Linear(128 + 128, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),

            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),

            nn.Linear(64, num_classes)
        )

    @staticmethod
    def normalize_per_channel(x):
        b, c, h, w = x.shape
        flat = x.view(b, c, -1)
        min_val = flat.min(dim=-1, keepdim=True)[0]
        max_val = flat.max(dim=-1, keepdim=True)[0]
        flat = (flat - min_val) / (max_val - min_val + 1e-8)
        return flat.view(b, c, h, w)

    def make_frequency_representation(self, x):
        fft = torch.fft.fft2(x, dim=(-2, -1))
        fft_shifted = torch.fft.fftshift(fft, dim=(-2, -1))

        amplitude = torch.abs(fft_shifted)
        log_amplitude = torch.log1p(amplitude)

        return self.normalize_per_channel(log_amplitude)

    def forward(self, x):
        fft_x = self.make_frequency_representation(x)

        rgb_feat = self.rgb_branch(x)
        fft_feat = self.fft_branch(fft_x)

        fused = torch.cat([rgb_feat, fft_feat], dim=1)
        logits = self.classifier(fused)
        return logits