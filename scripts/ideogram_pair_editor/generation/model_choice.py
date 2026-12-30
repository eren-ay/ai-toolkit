"""Bind a newly loaded NF4 engine to exactly one generation model."""


def configure_adapter(renderer, sd, label, checkpoint):
    if label == "base":
        if checkpoint is not None:
            raise ValueError("Base requires an empty adapter path")
        return None
    if not checkpoint:
        raise ValueError("LoRA checkpoint missing")
    network = renderer.attach(sd)
    renderer.select_adapter(network, checkpoint)
    return renderer.checksum(checkpoint)
