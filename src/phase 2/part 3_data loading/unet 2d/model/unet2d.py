import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Sequential(

            # Convolution 1
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            # Convolution 2
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class Down(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.down = nn.Sequential(

            nn.MaxPool2d(kernel_size=2, stride=2),

            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.down(x)

class Up(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2
        )

        self.conv = DoubleConv(
            out_channels * 2,
            out_channels
        )

    def forward(self, x, skip):

        # Upsampling
        x = self.up(x)

        # Điều chỉnh kích thước nếu cần
        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(
                x,
                size=skip.shape[2:],
                mode="bilinear",
                align_corners=False
            )

        # Skip Connection
        x = torch.cat([skip, x], dim=1)

        # Feature extraction
        return self.conv(x)


class UNet2D(nn.Module):

    def __init__(
        self,
        in_channels=4,
        out_channels=1,
        base_channels=16
    ):
        super().__init__()

        # Encoder
        self.inc = DoubleConv(
            in_channels,
            base_channels
        )

        self.down1 = Down(
            base_channels,
            base_channels * 2
        )

        self.down2 = Down(
            base_channels * 2,
            base_channels * 4
        )

        self.down3 = Down(
            base_channels * 4,
            base_channels * 8
        )

        self.down4 = Down(
            base_channels * 8,
            base_channels * 16
        )

        # Decoder
        self.up1 = Up(
            base_channels * 16,
            base_channels * 8
        )

        self.up2 = Up(
            base_channels * 8,
            base_channels * 4
        )

        self.up3 = Up(
            base_channels * 4,
            base_channels * 2
        )

        self.up4 = Up(
            base_channels * 2,
            base_channels
        )

        # Output layer
        self.outc = nn.Conv2d(
            base_channels,
            out_channels,
            kernel_size=1
        )

    def forward(self, x):

        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        # Bottleneck
        x5 = self.down4(x4)

        # Decoder + Skip Connections
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        # Output
        return self.outc(x)

