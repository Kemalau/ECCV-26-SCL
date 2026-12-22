# encoding: utf-8
"""
@author:  sherlock
@contact: sherlockliao01@gmail.com
"""

from .defaults import _C as cfg
from .defaults import _C as cfg_test


def _method_option(key, value):
    """Translate method options from the initial public release."""
    for old, new in (("NFC_", "CNM_"), ("SCFG_", "FDSNORM_"), ("SCNORM_", "FDSNORM_")):
        if key.startswith(old):
            key = new + key[len(old):]
            break
    if key in ("FREQ_NORM_KIND", "FREQ_NORM_POS0_KIND") and value == "scfg":
        value = "fdsnorm"
    return key, value


def merge_options(config, filename, options):
    if filename:
        with open(filename, encoding="utf-8") as stream:
            loaded = config.load_cfg(stream)
        methods = loaded.get("CHANGE", {}).get("METHODS", {})
        for key, value in list(methods.items()):
            new, value = _method_option(key, value)
            if new != key:
                if new in methods:
                    raise ValueError(f"Conflicting method options: {key} and {new}")
                del methods[key]
            methods[new] = value
        config.merge_from_other_cfg(loaded)
    options = list(options or [])
    prefix = "CHANGE.METHODS."
    for i in range(0, len(options) - 1, 2):
        if options[i].startswith(prefix):
            key, options[i + 1] = _method_option(options[i][len(prefix):], options[i + 1])
            options[i] = prefix + key
    config.merge_from_list(options)
