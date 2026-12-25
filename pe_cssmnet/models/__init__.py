"""Model registry: build any model by name from a config file."""


def build_model(name, num_classes, **kwargs):
    name = name.lower()
    if name == "cdscnn":
        from .cdscnn import build_cdscnn
        return build_cdscnn(num_classes, **kwargs)
    if name == "pe_cssmnet":
        from .pe_cssmnet import build_pe_cssmnet
        return build_pe_cssmnet(num_classes, **kwargs)
    if name == "pe_cssmnet_v3":
        from .pe_cssmnet_v3 import build_pe_cssmnet_v3
        return build_pe_cssmnet_v3(num_classes, **kwargs)
    if name == "mdscnet":
        from .mdscnet import build_mdscnet
        return build_mdscnet(num_classes, **kwargs)
    if name == "mdscnet_v2":
        from .mdscnet import build_mdscnet_v2
        return build_mdscnet_v2(num_classes, **kwargs)
    if name == "mamca":
        from .mamca_torch import build_mamca
        return build_mamca(num_classes, **kwargs)
    raise ValueError(f"unknown model '{name}'")


def count_params(model):
    return sum(p.numel() for p in model.parameters())
