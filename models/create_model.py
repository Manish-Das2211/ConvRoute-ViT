import torch.nn as nn

def _parse_layer_str(raw, depth, name='layers'):
    """
    Parse a comma-separated string or iterable of 1-indexed layer numbers.
    Returns a sorted tuple of ints, or () if empty/None.
    Raises ValueError if any index is out of [1, depth].
    """
    if raw is None:
        return ()

    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return ()
        parsed = tuple(sorted(set(
            int(x.strip()) for x in raw.split(',') if x.strip()
        )))
    else:
        parsed = tuple(sorted(set(int(x) for x in raw)))

    if parsed:
        if min(parsed) < 1:
            raise ValueError(
                f"{name} contains invalid layer {min(parsed)}. "
                f"Layer indices must start from 1."
            )
        if max(parsed) > depth:
            raise ValueError(
                f"{name} entry {max(parsed)} exceeds model depth={depth}."
            )
    return parsed


def create_model(img_size, n_classes, args, detection=False):
    model_name = getattr(args, "model", None)
    if model_name is None:
        raise ValueError("args.model is required.")

    # ----------------------------
    # common defaults
    # ----------------------------
    channel = getattr(args, "channel", None)
    if channel is None:
        channel = 192

    heads = getattr(args, "heads", None)
    if heads is None:
        heads = 12

    depth = getattr(args, "depth", None)
    if depth is None:
        depth = 9

    sd = getattr(args, "sd", None)
    if sd is None:
        sd = 0.1

    warmup = getattr(args, "warmup", None)
    if warmup is None:
        warmup = 10

    if channel % heads != 0:
        raise ValueError(
            f"Invalid configuration: channel={channel} must be divisible by heads={heads}."
        )

    def get_patch_size(img_size):
        """
        Return patch size according to input image resolution.

        32x32   -> 4x4 patches
        64x64   -> 8x8 patches
        224x224 -> 16x16 patches
        400x400 -> 16x16 patches
        """

        if img_size == 32:
            return 4

        elif img_size == 64:
            return 8

        elif img_size == 224:
            return 16

        elif img_size == 400:
            return 16

        else:
            raise ValueError(
                f"Unsupported img_size={img_size}. "
                f"Expected one of 32, 64, 224, 400."
            )

    def parse_route_layers(route_layers_value, max_depth, model_label):
        if isinstance(route_layers_value, str):
            route_layers = tuple(
                sorted(set(int(x.strip()) for x in route_layers_value.split(",") if x.strip()))
            )
        else:
            route_layers = tuple(sorted(set(int(x) for x in route_layers_value)))

        if len(route_layers) == 0:
            raise ValueError(f"route_layers cannot be empty for {model_label}.")
        if min(route_layers) < 2:
            raise ValueError(
                f"Minimum valid routed layer is 2 for {model_label}, got {route_layers}."
            )
        if max(route_layers) > max_depth:
            raise ValueError(
                f"Route layer exceeds model depth={max_depth} for {model_label}, got {route_layers}."
            )
        return route_layers

    # Generic patch-size selection. The model factory does not inspect the dataset name.
    patch_size = getattr(args, "patch_size", None)
    if patch_size is None:
        patch_size = get_patch_size(img_size)
    patch_size = int(patch_size)

    if patch_size <= 0:
        raise ValueError(f"patch_size must be > 0, got {patch_size}.")
    if img_size % patch_size != 0:
        raise ValueError(
            f"img_size={img_size} must be divisible by patch_size={patch_size}."
        )

    num_patches = (img_size // patch_size) ** 2
    elif model_name == "vit_convroute":
        from .vit_convroute import ViT

        conv_patch_size = get_patch_size(img_size)

        model = ViT(
            img_size=img_size,
            patch_size=conv_patch_size,
            num_classes=n_classes,
            dim=192,
            mlp_dim_ratio=2,
            depth=12, 
            heads=12,
            dim_head=192 // 12,
            stochastic_depth=sd,
            route_layers=(4, 6),
            keep_rates=(0.8, 0.8),
            pool_hw=(2, 2),
            warmup_epochs=warmup,
            score_blend_alpha=0.0,
        )
return model


