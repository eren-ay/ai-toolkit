"""Load fused Ideogram 4.6 bitsandbytes checkpoints without unpacking the base."""

import torch
from torch import nn

from .transformer import Ideogram4Transformer2DModel

NF4_SUFFIX = ".weight.quant_state.bitsandbytes__nf4"


def load_nf4_transformer(state_dict: dict, dtype: torch.dtype) -> Ideogram4Transformer2DModel:
    import bitsandbytes as bnb

    # The physical weight shape is (numel / 2, 1). Let bitsandbytes decode
    # the logical shapes, scales and optional nested quantization metadata.
    names = [k.removesuffix(NF4_SUFFIX) for k in state_dict if k.endswith(NF4_SUFFIX)]
    if not names or "layers.0.attention.qkv.weight" not in state_dict:
        raise ValueError("Expected an Ideogram 4.6 NF4 checkpoint with fused QKV weights.")
    stats_by_weight = {name + ".weight": {} for name in names}
    remaining = {}
    for key, value in state_dict.items():
        prefix, separator, _ = key.partition(".weight.")
        weight_key = prefix + ".weight"
        if separator and weight_key in stats_by_weight:
            stats_by_weight[weight_key][key] = value
        else:
            remaining[key] = value

    shapes = dict(remaining)
    packed = {}
    for key, stats in stats_by_weight.items():
        data = remaining.pop(key)
        weight = bnb.nn.Params4bit.from_prequantized(
            data=data, quantized_stats=stats, requires_grad=False, device="cpu"
        )
        shape = weight.quant_state.shape
        if (
            data.dtype != torch.uint8 or shape is None or len(shape) != 2
            or data.numel() != (shape.numel() + 1) // 2
        ):
            raise ValueError(f"Invalid NF4 weight storage for {key}")
        shapes[key] = torch.empty(shape, device="meta")
        packed[key] = weight

    config = Ideogram4Transformer2DModel.aitk_config_from_state_dict(shapes)
    if not config.ref_in_channels:
        raise ValueError("Ideogram 4.6 requires a reference latent projection.")
    with torch.device("meta"):
        model = Ideogram4Transformer2DModel(config)
        for key, weight in packed.items():
            path = key.removesuffix(".weight")
            original = model.get_submodule(path)
            if not isinstance(original, nn.Linear) or original.weight.shape != shapes[key].shape:
                raise ValueError(f"Unexpected NF4 projection shape for {key}")
            layer = bnb.nn.Linear4bit(
                original.in_features, original.out_features, bias=original.bias is not None,
                compute_dtype=dtype, quant_type="nf4",
            )
            layer.weight = weight
            layer.quant_state = weight.quant_state
            weight.module = layer
            model.set_submodule(path, layer)

    # Modulation, biases, norms and embeddings remain in the compute dtype.
    ordinary = {}
    for key, value in remaining.items():
        if value.dtype == torch.uint8:
            raise ValueError(f"Missing NF4 metadata or unrecognized packed tensor: {key}")
        ordinary[key] = value.to(dtype) if value.is_floating_point() else value
    missing, unexpected = model.load_state_dict(ordinary, assign=True, strict=False)
    if set(missing) != set(packed) or unexpected:
        raise ValueError(
            f"Invalid NF4 checkpoint: missing {set(missing) - set(packed)}, "
            f"unexpected {unexpected}"
        )
    model.requires_grad_(False)
    model.is_bnb_nf4 = True
    return model
