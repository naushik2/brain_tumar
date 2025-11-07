import torch
import torch.nn as nn

class ConvBlock3D(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.seq = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout3d(p=dropout) if dropout > 0 else nn.Identity(),
        )
    def forward(self, x): return self.seq(x)

class UNet3D(nn.Module):
    def __init__(self, in_channels=4, base_channels=24, depth=4, out_classes=4, dropout=0.0):
        super().__init__()
        chs = [base_channels * (2**i) for i in range(depth)]
        self.enc = nn.ModuleList()
        self.pool = nn.ModuleList()
        prev = in_channels
        for c in chs:
            self.enc.append(ConvBlock3D(prev, c, dropout=dropout))
            self.pool.append(nn.MaxPool3d(2))
            prev = c
        self.bottleneck = ConvBlock3D(chs[-1], chs[-1]*2, dropout=dropout)

        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        rev = list(reversed(chs))
        prev = chs[-1]*2
        for c in rev:
            self.up.append(nn.ConvTranspose3d(prev, c, 2, stride=2))
            self.dec.append(ConvBlock3D(prev, c, dropout=dropout))
            prev = c
        self.head = nn.Conv3d(prev, out_classes, 1)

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
            if out.shape[-3:] != skip.shape[-3:]:
                dz = skip.shape[-3] - out.shape[-3]
                dy = skip.shape[-2] - out.shape[-2]
                dx = skip.shape[-1] - out.shape[-1]
                out = nn.functional.pad(out, [dx//2, dx-dx//2, dy//2, dy-dy//2, dz//2, dz-dz//2])
            out = torch.cat([skip, out], dim=1)
            out = dec(out)
        return self.head(out)
