# ---------------------------------------------------------------------------
# BSRGAN (cszn/KAIR)
# Weights: BSRGAN.pth (RRDBNet(3, 3, 64, 23, gc=32))
# ---------------------------------------------------------------------------

def setup(ctx):
    repo = os.path.join(ctx.workdir, "esrgan_repo")
    weights = os.path.join(ctx.workdir, "BSRGAN.pth")
    ctx.download(
        "https://github.com/cszn/KAIR/releases/download/v1.0/BSRGAN.pth",
        weights,
        min_bytes=50_000_000,
    )
    mod = ctx.load_module_from_file(
        "rrdb_bsrgan_arch", os.path.join(repo, "RRDBNet_arch.py")
    )
    model = mod.RRDBNet(in_nc=3, out_nc=3, nf=64, nb=23, gc=32)
    checkpoint = torch.load(weights, map_location="cpu")
    report = ctx.strict_report(model, checkpoint)
    return {
        "name": "BSRGAN",
        "repo": "https://github.com/cszn/KAIR",
        "model": model,
        "report": report,
        "range": 1.0,
    }
