from monai.transforms import (
    Compose, RandRotate, RandFlip, RandZoom, RandGaussianNoise, RandBiasField,
    EnsureChannelFirstd, EnsureTyped, SpatialPadd, RandGridDistortion, RandAdjustContrastd
)

def train_2d_transforms(patch_size=(256,256)):
    return Compose([
        EnsureTyped(keys=['image','label']),
        RandFlip(keys=['image','label'], prob=0.5, spatial_axis=1),
        RandRotate(keys=['image','label'], range_x=0.174, prob=0.3),
        RandZoom(keys=['image','label'], min_zoom=0.9, max_zoom=1.1, prob=0.25, keep_size=True),
        RandGridDistortion(keys=['image','label'], prob=0.2),
        RandAdjustContrastd(keys=['image'], prob=0.3, gamma=(0.7,1.4)),
        RandBiasField(keys=['image'], prob=0.3),
        RandGaussianNoise(keys=['image'], prob=0.15),
        SpatialPadd(keys=['image','label'], spatial_size=patch_size)
    ])

def val_2d_transforms(patch_size=(256,256)):
    return Compose([
        EnsureTyped(keys=['image','label']),
        SpatialPadd(keys=['image','label'], spatial_size=patch_size)
    ])
