

# ---------------------------------------------------------------------------
# HAT (XPixelGroup/HAT @ e76bed7, release era 2023-04-28)
# Network definition exactly as options/test/HAT_SRx4_ImageNet-pretrain.yml
# (window 16, CAB compress 3 / squeeze 30, conv_scale 0.01, overlap 0.5).
# That yml sets param_key_g 'params_ema' and strict_load_g true.
# Weights: HAT_SRx4_ImageNet-pretrain.pth from the official Drive folder.
# hat_arch.py only needs to_2tuple / trunc_normal_ from
# basicsr.archs.arch_util; those helpers are re-exported from timm (their
# original source) through a small stand-in module.
# Unlike SwinIR, this HAT code has no internal check_image_size: its
# window partition requires H and W to be multiples of the window size
# (16). Inputs are therefore reflect-padded to a multiple of 16 before
# the forward pass and the output is cropped back to exactly 4H x 4W
# (the same conditioning SwinIR applies internally).
# ---------------------------------------------------------------------------

def setup(ctx):
    repo = ctx.get_repo("https://github.com/XPixelGroup/HAT", "e76bed7", "hat_repo")
    try:
        import einops  # noqa: F401
    except ImportError:
        ctx.shell([sys.executable, "-m", "pip", "install", "-q", "einops"])
    try:
        import timm  # noqa: F401
    except ImportError:
        ctx.shell([sys.executable, "-m", "pip", "install", "-q", "timm"])
    weights = os.path.join(ctx.workdir, "HAT_SRx4_ImageNet-pretrain.pth")
    ctx.download_gdrive("1cxls85ZE7kalhNy47eBJI_L_Lwf9hxRI", weights, min_bytes=50_000_000)
    ctx.stub_package("basicsr")
    ctx.stub_registry()
    ctx.stub_package("basicsr.archs")
    from timm.models.layers import to_2tuple, trunc_normal_

    util_mod = types.ModuleType("basicsr.archs.arch_util")
    util_mod.to_2tuple = to_2tuple
    util_mod.trunc_normal_ = trunc_normal_
    sys.modules["basicsr.archs.arch_util"] = util_mod
    hat_mod = ctx.load_module_from_file(
        "hat_arch", os.path.join(repo, "hat", "archs", "hat_arch.py")
    )
    model = hat_mod.HAT(
        upscale=4,
        in_chans=3,
        img_size=64,
        window_size=16,
        compress_ratio=3,
        squeeze_factor=30,
        conv_scale=0.01,
        overlap_ratio=0.5,
        img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6],
        embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=2,
        upsampler="pixelshuffle",
        resi_connection="1conv",
    )
    checkpoint = torch.load(weights, map_location="cpu")
    report = ctx.strict_report(model, checkpoint["params_ema"])
    report["param_key"] = "params_ema"

    def forward(tensor):
        import torch.nn.functional as _f

        h, w = tensor.shape[2], tensor.shape[3]
        pad_h = (16 - h % 16) % 16
        pad_w = (16 - w % 16) % 16
        if pad_h or pad_w:
            tensor = _f.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")
        out = model(tensor)
        return out[:, :, : 4 * h, : 4 * w]

    return {
        "name": "HAT",
        "repo": "https://github.com/XPixelGroup/HAT",
        "commit": "e76bed7",
        "model": model,
        "forward": forward,
        "report": report,
        "extra": {"input_padding": "reflect to multiple of window_size 16, output cropped to 4H x 4W"},
        "range": 1.0,
    }
