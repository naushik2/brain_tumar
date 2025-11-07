import torch
import torch.nn as nn

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.seq = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity(),
        )
    def forward(self, x): return self.seq(x)

class UNet2D(nn.Module):
    def __init__(self, in_channels=4, base_channels=32, depth=4, out_classes=4, dropout=0.0):
        super().__init__()
        chs = [base_channels * (2**i) for i in range(depth)]
        self.enc = nn.ModuleList()
        self.pool = nn.ModuleList()
        prev = in_channels
        for c in chs:
            self.enc.append(ConvBlock(prev, c, dropout=dropout))
            self.pool.append(nn.MaxPool2d(2))
            prev = c
        self.bottleneck = ConvBlock(chs[-1], chs[-1]*2, dropout=dropout)

        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        rev = list(reversed(chs))
        prev = chs[-1]*2
        for c in rev:
            self.up.append(nn.ConvTranspose2d(prev, c, 2, stride=2))
            self.dec.append(ConvBlock(prev, c, dropout=dropout))
            prev = c
        self.head = nn.Conv2d(prev, out_classes, 1)

    def forward(self, x):
        feats = []
        out = x
        for enc, pool in zip(self.enc, self.pool):
            out = enc(out)
            feats.append(out)
            out = pool(out)
        out = self.bottleneck(out)
        for up, dec, skip in zip(self.up, self.dec, reversed(feats)):
            out = up(out)
            # pad if needed
            if out.shape[-2:] != skip.shape[-2:]:
                diffY = skip.shape[-2] - out.shape[-2]
                diffX = skip.shape[-1] - out.shape[-1]
                out = nn.functional.pad(out, [diffX//2, diffX - diffX//2, diffY//2, diffY - diffY//2])
            out = torch.cat([skip, out], dim=1)
            out = dec(out)
        return self.head(out)
