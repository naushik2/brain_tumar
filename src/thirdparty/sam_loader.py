import torch, os

def load_sam_or_medsam(arch: str = 'vit_b', ckpt_path: str = None):
    """
    Tries to load Segment Anything (SAM) first, then MedSAM.
    Returns: model, preprocess_transform (ResizeLongestSide), pixel_mean, pixel_std
    """
    try:
        from segment_anything import sam_model_registry
        from segment_anything.utils.transforms import ResizeLongestSide
        model = sam_model_registry[arch](checkpoint=ckpt_path)
        model.eval()
        return model, ResizeLongestSide(model.image_encoder.img_size), model.pixel_mean, model.pixel_std
    except Exception as e1:
        try:
            # Hypothetical MedSAM registry (user needs to match their fork's API)
            from medsam.segment_anything import sam_model_registry
            from medsam.segment_anything.utils.transforms import ResizeLongestSide
            model = sam_model_registry[arch](checkpoint=ckpt_path)
            model.eval()
            return model, ResizeLongestSide(model.image_encoder.img_size), model.pixel_mean, model.pixel_std
        except Exception as e2:
            raise RuntimeError(f"Failed to import SAM/MedSAM. Please install 'segment-anything' or your MedSAM fork.\nFirst error: {e1}\nSecond error: {e2}")
