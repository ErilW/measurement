# ---------------------------------------------------------------------------
# SPSR (Maclory/SPSR)
# Weights: spsr.pth (SPSRNet(3, 3, 64, 23, gc=32, upscale=4))
# ---------------------------------------------------------------------------

def setup(ctx):
    repo = os.path.join(ctx.workdir, "spsr_repo")
    weights = os.path.join(ctx.workdir, "spsr.pth")
    if not os.path.isfile(weights):
        raise FileNotFoundError(f"Bobot SPSR tidak ditemukan: {weights}")

    mod_dir = os.path.join(repo, "code", "models", "modules")
    ctx.stub_package("spsr_modules", mod_dir)
    ctx.load_module_from_file(
        "spsr_modules.block", os.path.join(mod_dir, "block.py")
    )
    ctx.load_module_from_file(
        "spsr_modules.spectral_norm", os.path.join(mod_dir, "spectral_norm.py")
    )
    arch_mod = ctx.load_module_from_file(
        "spsr_modules.architecture", os.path.join(mod_dir, "architecture.py")
    )
    model = arch_mod.SPSRNet(
        in_nc=3, out_nc=3, nf=64, nb=23, gc=32, upscale=4,
        norm_type=None, act_type="leakyrelu", mode="CNA", upsample_mode="upconv",
    )
    checkpoint = torch.load(weights, map_location="cpu")
    report = ctx.strict_report(model, checkpoint)
    return {
        "name": "SPSR",
        "repo": "https://github.com/Maclory/SPSR",
        "model": model,
        "report": report,
        "range": 1.0,
        "forward": lambda t: model(t)[1],
    }
