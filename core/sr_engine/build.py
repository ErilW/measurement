#!/usr/bin/env python3
"""Merakit script per model persis pola _build.py misi grid penuh:
script = _common.py (tanpa blok __main__) + _model_<model>.py + footer main.
EDSR pengecualian: script mandiri (edsr_script.py), dipakai apa adanya."""
import os

ENGINE = os.path.dirname(os.path.abspath(__file__))
SNIPPETS = {
    'SwinIR': '_model_swinir.py',
    'SwinIR-DIV2K': '_model_swinir_div2k.py',
    'RCAN': '_model_rcan.py',
    'HAT': '_model_hat.py',
    'Real-ESRGAN': '_model_realesrgan.py',
    'SAFMN': '_model_safmn.py',
    'SRFormer': '_model_srformer.py',
    'SPSR': '_model_spsr.py',
    'BSRGAN': '_model_bsrgan.py',
    'ESRGAN': '_model_esrgan.py',
}


def assemble(model):
    """Kembalikan path file script yang siap dijalankan untuk model ini."""
    if model == 'EDSR':
        return os.path.join(ENGINE, 'edsr_script.py')
    common = open(os.path.join(ENGINE, '_common.py')).read()
    snippet = open(os.path.join(ENGINE, SNIPPETS[model])).read()
    common = common.replace('if __name__ == "__main__":\n    main()\n', '')
    return common + snippet + '\n\nif __name__ == "__main__":\n    main()\n'
