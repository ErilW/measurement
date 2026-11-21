

# ---------------------------------------------------------------------------
# SwinIR (JingyunLiang/SwinIR @ 510b756, release era 2021-10-15)
# Classical SR x4 definition taken from the repo's main_test_swinir.py
# (SwinIR-M: depths 6x6, embed 180, heads 6x6, window 8, pixelshuffle,
# 1conv residual). Weights: 001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth
# from the official GitHub release, key 'params'.. The model is built with
# img_size=64 so the registered attention-mask buffers match the
# checkpoint; forward recomputes masks for other input sizes.
# ---------------------------------------------------------------------------

def setup(ctx):
    repo = ctx.get_repo("https://github.com/JingyunLiang/SwinIR", "510b756", "swinir_repo")
    try:
        import timm  # noqa: F401
    except ImportError:
        ctx.shell([sys.executable, "-m", "pip", "install", "-q", "timm"])
    weights = os.path.join(ctx.workdir, "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth")
    ctx.download(
        "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/"
        "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
        weights,
        min_bytes=50_000_000,
    )
    net_mod = ctx.load_module_from_file(
        "network_swinir", os.path.join(repo, "models", "network_swinir.py")
    )
    model = net_mod.SwinIR(
        upscale=4,
        in_chans=3,
        img_size=64,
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
    return {
        "name": "SwinIR",
        "repo": "https://github.com/JingyunLiang/SwinIR",
        "commit": "510b756",
        "model": model,
        "report": report,
        "range": 1.0,
    }
