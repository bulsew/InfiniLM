"""Model-family routing for dedicated native inference paths."""
from pathlib import Path
import json


def load_model(model_dir, **kwargs):
    config = json.loads((Path(model_dir)/'config.json').read_text())
    if config.get('model_type') == 'gemma4':
        from .gemma4.loader import load_model as load_gemma4
        return load_gemma4(model_dir, **kwargs)
    raise ValueError('This native model route does not support '+str(config.get('model_type')))
