"""
# models/unet.py
# Model for U-Net
"""

import torch.nn as nn
from .encoder import EncoderBlock
from .decoder import DecoderBlock


class UNet(nn.Module):
    """
    Main U-Net class

    Args:
        n_class: Number of image need to be classify, for binary image, it's 1
        firstLayerFilterCount: Based on the paper, filter on first layer and multiply by two for 
        each encoder and divide by two for each decoder
        dropoutRate: base dropout rate, multiply by i for i is the number of counted layer of
        a encoder block and reverse for decoder block
    """

    def __init__(self, n_class, firstLayerFilterCount, dropoutRate):
        super().__init__()
        # Encoder Blocks
        self.enc1 = EncoderBlock(n_class, firstLayerFilterCount, dropoutRate * 0, False)
        self.enc2 = EncoderBlock(
            firstLayerFilterCount, firstLayerFilterCount * 2, dropoutRate * 1, True
        )
        self.enc3 = EncoderBlock(
            firstLayerFilterCount * 2, firstLayerFilterCount * 4, dropoutRate * 2, True
        )
        self.enc4 = EncoderBlock(
            firstLayerFilterCount * 4, firstLayerFilterCount * 8, dropoutRate * 3, True
        )

        # Bottleneck
        self.bottleneck = EncoderBlock(
            firstLayerFilterCount * 8, firstLayerFilterCount * 16, dropoutRate * 4
        )

        # Decoder Blocks
        self.dec1 = DecoderBlock(
            firstLayerFilterCount * 16, firstLayerFilterCount * 8, dropoutRate * 3
        )
        self.dec2 = DecoderBlock(
            firstLayerFilterCount * 8, firstLayerFilterCount * 4, dropoutRate * 2
        )
        self.dec3 = DecoderBlock(
            firstLayerFilterCount * 4, firstLayerFilterCount * 2, dropoutRate * 1
        )
        self.dec4 = DecoderBlock(
            firstLayerFilterCount * 2, firstLayerFilterCount, dropoutRate * 0
        )

        # Output layer
        self.outconv = nn.Conv2d(firstLayerFilterCount, n_class, kernel_size=1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        
        # Bottleneck
        b = self.bottleneck(e4)

        # Decoder
        d1 = self.dec1(b, e4)
        d2 = self.dec2(d1, e3)
        d3 = self.dec3(d2, e2)
        d4 = self.dec4(d3, e1)

        # Output layer
        out = self.outconv(d4)
        out = nn.Sigmoid()(out)

        return out
