"""Model registry: build any model by name from a config file."""


def build_model(name, num_classes, **kwargs):
    name = name.lower()
    if name == "cdscnn":
        from .cdscnn import build_cdscnn
        return build_cdscnn(num_classes, **kwargs)
    if name == "pe_cssmnet":
        from .pe_cssmnet import build_pe_cssmnet
        return build_pe_cssmnet(num_classes, **kwargs)
    # added later: mdscnet, mamca
    raise ValueError(f"unknown model '{name}'")


def count_params(model):
    return sum(p.numel() for p in model.parameters())
