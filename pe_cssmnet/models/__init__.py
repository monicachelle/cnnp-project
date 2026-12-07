"""Model registry: build any model by name from a config file."""


def build_model(name, num_classes, **kwargs):
    name = name.lower()
    if name == "cdscnn":
        from .cdscnn import build_cdscnn
        return build_cdscnn(num_classes, **kwargs)
    # added in later days: pe_cssmnet, mdscnet, mamca
    raise ValueError(f"unknown model '{name}'")


def count_params(model):
    return sum(p.numel() for p in model.parameters())
