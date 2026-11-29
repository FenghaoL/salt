"""Keep Transformers from importing the inherited, incompatible FlashAttention wheel."""


def disable_legacy_flash_attention():
    import transformers.utils
    import transformers.utils.import_utils

    def unavailable():
        return False

    transformers.utils.is_flash_attn_2_available = unavailable
    transformers.utils.import_utils.is_flash_attn_2_available = unavailable
