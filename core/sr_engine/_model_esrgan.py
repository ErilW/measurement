# ---------------------------------------------------------------------------
# ESRGAN (xinntao/ESRGAN)
# Weights: RRDB_ESRGAN_x4.pth (RRDBNet(3, 3, 64, 23, gc=32))
# ---------------------------------------------------------------------------

def setup(ctx):
    repo = os.path.join(ctx.workdir, "esrgan_repo")
    weights = os.path.join(ctx.workdir, "RRDB_ESRGAN_x4.pth")
    if not os.path.isfile(weights):
        raise FileNotFoundError(f"Bobot ESRGAN tidak ditemukan: {weights}")
    mod = ctx.load_module_from_file(
        "rrdb_esrgan_arch", os.path.join(repo, "RRDBNet_arch.py")
    )
    model = mod.RRDBNet(in_nc=3, out_nc=3, nf=64, nb=23, gc=32)
    checkpoint = torch.load(weights, map_location="cpu")
    report = ctx.strict_report(model, checkpoint)
    return {
        "name": "ESRGAN",
        "repo": "https://github.com/xinntao/ESRGAN",
        "model": model,
        "report": report,
        "range": 1.0,
    }
