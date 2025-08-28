"""
# models/decoder.py
# Decoder block for U-Net
"""
import torch
from torch import nn
from .attention import AttentionGate

class DecoderBlock(nn.Module):
    """
    U-Net Decoder Block

    Args:
        in_channels: Input channels
        out_channels: Output channels
        dropout_rate: Base drop out rate
    """

    def __init__(self, in_channels, out_channels, dropout_rate):
        super(DecoderBlock, self).__init__()
        self.upconv = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2
        )
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.dropout = nn.Dropout2d(p=dropout_rate)
        self.attention = AttentionGate(
            F_g=out_channels, F_l=out_channels, F_int=out_channels // 2
        )
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_in", nonlinearity="relu")
        nn.init.kaiming_normal_(self.conv2.weight, mode="fan_in", nonlinearity="relu")
        nn.init.kaiming_normal_(self.upconv.weight, mode="fan_in", nonlinearity="relu")

    def forward(self, x, x_skip):
        x = self.upconv(x)

        x_skip_attend = self.attention(g=x, x=x_skip)
        x = torch.cat([x, x_skip_attend], dim=1)

        x = self.conv1(x)
        x = nn.ELU(inplace=True)(x)
        x = self.dropout(x)
        x = self.conv2(x)
        x = nn.ELU(inplace=True)(x)
        return x
