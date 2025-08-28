"""
# models/encoder.py
# Encoder Block for U-Net
"""

from torch import nn


class EncoderBlock(nn.Module):
    """
    U-Net Encoder Block
    Args:
        in_channels: Input channels
        out_channels: Output channels
        dropout_rate: Base drop out rate
        use_maxpool: Is this encoder block will be using max pool?
    """

    def __init__(self, in_channels, out_channels, dropout_rate, use_maxpool=True):
        super(EncoderBlock, self).__init__()
        self.use_maxpool = use_maxpool
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.dropout = nn.Dropout2d(p=dropout_rate)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.maxpool = nn.MaxPool2d((2, 2))
        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_in", nonlinearity="relu")
        nn.init.kaiming_normal_(self.conv2.weight, mode="fan_in", nonlinearity="relu")

    def forward(self, x):
        if self.use_maxpool:
            x = self.maxpool(x)
        x = self.conv1(x)
        x = nn.ELU(inplace=True)(x)
        x = self.dropout(x)
        x = self.conv2(x)
        x = nn.ELU(inplace=True)(x)
        return x
