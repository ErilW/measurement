

# ---------------------------------------------------------------------------
# Real-ESRGAN (xinntao/Real-ESRGAN @ 2ed9863, tag v0.1.1, 2021-07-25)
# Generator architecture RRDBNet comes from the project's BasicSR
# dependency, pinned at the release-week commit 798ca1e. The official
# v0.1.1 inference script builds RRDBNet(3, 3, 64 feats, 23 blocks,
# 32 growth, scale 4) and loads 'params_ema' with strict=True from
# RealESRGAN_x4plus.pth (official GitHub release v0.1.0).
# Only the two needed BasicSR modules are loaded, with tiny stand-ins for
# the registry / logger / deformable-conv imports they reference.
# ---------------------------------------------------------------------------

def setup(ctx):
    ctx.get_repo("https://github.com/xinntao/Real-ESRGAN", "2ed9863", "realesrgan_repo")
    basicsr_repo = ctx.get_repo(
        "https://github.com/XPixelGroup/BasicSR",
        "798ca1e654df4382db263fa59ed936ac3cf2bd6d",
        "basicsr_repo",
    )
    weights = os.path.join(ctx.workdir, "RealESRGAN_x4plus.pth")
    ctx.download(
        "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/"
        "RealESRGAN_x4plus.pth",
        weights,
        min_bytes=50_000_000,
    )
    archs_dir = os.path.join(basicsr_repo, "basicsr", "archs")
    ctx.stub_package("basicsr", os.path.join(basicsr_repo, "basicsr"))
    ctx.stub_basicsr_utils()
    ctx.stub_registry()
    ctx.stub_dcn()
    ctx.stub_package("basicsr.archs", archs_dir)
    ctx.load_module_from_file(
        "basicsr.archs.arch_util", os.path.join(archs_dir, "arch_util.py")
    )
    rrdb_mod = ctx.load_module_from_file(
        "basicsr.archs.rrdbnet_arch", os.path.join(archs_dir, "rrdbnet_arch.py")
    )
    model = rrdb_mod.RRDBNet(
        num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4
    )
    checkpoint = torch.load(weights, map_location="cpu")
    report = ctx.strict_report(model, checkpoint["params_ema"])
    report["param_key"] = "params_ema"
    return {
        "name": "Real-ESRGAN",
        "repo": "https://github.com/xinntao/Real-ESRGAN",
        "commit": "2ed9863",
        "model": model,
        "report": report,
        "range": 1.0,
    }
