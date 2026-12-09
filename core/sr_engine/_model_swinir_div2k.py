# ---------------------------------------------------------------------------
# SwinIR DIV2K (JingyunLiang/SwinIR)
# Weights: 001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth (img_size=48, window_size=8)
# ---------------------------------------------------------------------------

def setup(ctx):
    import torch.nn.functional as _F

    repo = ctx.get_repo("https://github.com/JingyunLiang/SwinIR", "510b756", "swinir_repo")
    try:
        import timm  # noqa: F401
    except ImportError:
        ctx.shell([sys.executable, "-m", "pip", "install", "-q", "timm"])
    weights = os.path.join(ctx.workdir, "001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth")
    ctx.download(
        "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/"
        "001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth",
        weights,
        min_bytes=50_000_000,
    )
    net_mod = ctx.load_module_from_file(
        "network_swinir", os.path.join(repo, "models", "network_swinir.py")
    )
    model = net_mod.SwinIR(
        upscale=4,
        in_chans=3,
        img_size=48,
        window_size=8,
        img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6],
        embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=2,
        upsampler="pixelshuffle",
        resi_connection="1conv",
    )
    checkpoint = torch.load(weights, map_location="cpu")
    state = checkpoint["params"] if "params" in checkpoint else checkpoint
    report = ctx.strict_report(model, state)

    def _forward(t):
        _, _, h, w = t.shape
        ws = 8
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        if pad_h or pad_w:
            t_pad = _F.pad(t, (0, pad_w, 0, pad_h), mode="reflect")
            out = model(t_pad)
            return out[:, :, : h * 4, : w * 4]
        return model(t)

    return {
        "name": "SwinIR-DIV2K",
        "repo": "https://github.com/JingyunLiang/SwinIR",
        "commit": "510b756",
        "model": model,
        "report": report,
        "range": 1.0,
        "forward": _forward,
    }
