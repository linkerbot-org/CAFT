import inspect

import transformers


def check_whether_transformers_replace_is_installed_correctly():
    if transformers.__version__ != "4.53.2":
        return False
    try:
        from transformers.models.gemma.modeling_gemma import GemmaRMSNorm
    except ImportError:
        return False
    return "active_tail_tokens" in inspect.signature(GemmaRMSNorm.forward).parameters
