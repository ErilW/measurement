# ---------------------------------------------------------------------------
# SRFormer (HVision-NKU/SRFormer)
# Weights: SRFormer_SRx4_DF2K.pth (img_size=64, window_size=22, embed_dim=180)
# ---------------------------------------------------------------------------

def setup(ctx):
    import torch.nn.functional as _F

    repo = os.path.join(ctx.workdir, "srformer_repo")
    weights = os.path.join(ctx.workdir, "SRFormer_SRx4_DF2K.pth")
    if not os.path.isfile(weights):
        raise FileNotFoundError(f"Bobot SRFormer tidak ditemukan: {weights}")
    try:
        import timm  # noqa: F401
    except ImportError:
        ctx.shell([sys.executable, "-m", "pip", "install", "-q", "timm"])

    archs_dir = os.path.join(repo, "basicsr", "archs")
    ctx.stub_package("basicsr", os.path.join(repo, "basicsr"))
    ctx.stub_basicsr_utils()
    ctx.stub_registry()
    ctx.stub_dcn()
    ctx.stub_package("basicsr.archs", archs_dir)
    ctx.load_module_from_file(
        "basicsr.archs.arch_util", os.path.join(archs_dir, "arch_util.py")
    )
    mod = ctx.load_module_from_file(
        "basicsr.archs.srformer_arch", os.path.join(archs_dir, "srformer_arch.py")
    )
    model = mod.SRFormer(
        upscale=4,
        in_chans=3,
        img_size=64,
        window_size=22,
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
        ws = 22
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        if pad_h or pad_w:
            t_pad = _F.pad(t, (0, pad_w, 0, pad_h), mode="reflect")
            out = model(t_pad)
            return out[:, :, : h * 4, : w * 4]
        return model(t)

    return {
        "name": "SRFormer",
        "repo": "https://github.com/HVision-NKU/SRFormer",
        "model": model,
        "report": report,
        "range": 1.0,
        "forward": _forward,
    }
