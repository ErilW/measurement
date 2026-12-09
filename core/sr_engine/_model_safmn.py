# ---------------------------------------------------------------------------
# SAFMN (sunny2109/SAFMN)
# Weights: SAFMN_DF2K_x4.pth (dim=36, n_blocks=8, ffn_scale=2.0, x4)
# ---------------------------------------------------------------------------

def setup(ctx):
    repo = os.path.join(ctx.workdir, "safmn_repo")
    weights = os.path.join(ctx.workdir, "SAFMN_DF2K_x4.pth")
    ctx.download(
        "https://huggingface.co/Meloo/SAFMN/resolve/main/SAFMN_DF2K_x4.pth",
        weights,
        min_bytes=500_000,
    )
    ctx.stub_package("basicsr", os.path.join(repo, "basicsr"))
    ctx.stub_basicsr_utils()
    ctx.stub_registry()
    mod = ctx.load_module_from_file(
        "safmn_arch", os.path.join(repo, "basicsr", "archs", "safmn_arch.py")
    )
    model = mod.SAFMN(dim=36, n_blocks=8, ffn_scale=2.0, upscaling_factor=4)
    checkpoint = torch.load(weights, map_location="cpu")
    state = checkpoint["params"] if "params" in checkpoint else checkpoint
    report = ctx.strict_report(model, state)
    return {
        "name": "SAFMN",
        "repo": "https://github.com/sunny2109/SAFMN",
        "model": model,
        "report": report,
        "range": 1.0,
    }
