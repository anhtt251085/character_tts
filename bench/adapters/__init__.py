from importlib import import_module

ADAPTERS = {
    "vcp2": "Vcp2",
    "vnt3": "Vnt3",
    "moss_local": "MossLocal",
    "qwen3": "Qwen3",
    "moss_nano": "MossNano",
}


def get_adapter(name):
    """Import lazily: each adapter's dependencies exist only in its own venv."""
    return getattr(import_module(f"bench.adapters.{name}"), ADAPTERS[name])
