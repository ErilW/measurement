

# ---------------------------------------------------------------------------
# RCAN (yulunzhang/RCAN @ 72ae665, release era 2018-09-12)
# Official weights: models_ECCV2018RCAN.zip from the repo's Dropbox link,
# file RCAN_BIX4.pt. Config follows the repo's own x4 command:
# G10 R20, 64 feats, reduction 16, DIV2K mean, rgb_range 255.
# ---------------------------------------------------------------------------

def setup(ctx):
    import glob as _glob
    import zipfile

    repo = ctx.get_repo("https://github.com/yulunzhang/RCAN", "72ae665", "rcan_repo")
    zpath = os.path.join(ctx.workdir, "models_ECCV2018RCAN.zip")
    ctx.download(
        "https://www.dropbox.com/s/qm9vc0p0w9i4s0n/models_ECCV2018RCAN.zip?dl=1",
        zpath,
        min_bytes=50_000_000,
    )
    extract_dir = os.path.join(ctx.workdir, "rcan_weights")
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(extract_dir)
    candidates = _glob.glob(os.path.join(extract_dir, "**", "RCAN_BIX4.pt"), recursive=True)
    if not candidates:
        raise RuntimeError("RCAN_BIX4.pt not found in the official zip")
    ctx.stub_package("model", os.path.join(repo, "RCAN_TestCode", "code", "model"))
    import importlib

    importlib.import_module("model.common")
    rcan_mod = importlib.import_module("model.rcan")
    args = types.SimpleNamespace(
        n_resgroups=10,
        n_resblocks=20,
        n_feats=64,
        reduction=16,
        res_scale=1,
        scale=[4],
        rgb_range=255,
        n_colors=3,
        data_train="DIV2K",
    )
    model = rcan_mod.RCAN(args)
    checkpoint = torch.load(candidates[0], map_location="cpu")
    report = ctx.strict_report(model, checkpoint)
    return {
        "name": "RCAN",
        "repo": "https://github.com/yulunzhang/RCAN",
        "commit": "72ae665",
        "model": model,
        "report": report,
        "range": 255.0,
    }
