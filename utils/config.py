import os
import yaml

def load_config(file):
    """
    Loads a yaml configuration file.

    Args:
        file: specific yaml to load, e.g. "data", "model", or "training"

    Returns:
        configuration data in most appropriate python format
    """
    path = os.path.join(os.path.dirname(__file__),"..","configs",file)
    with open(path, "r") as f:
        return yaml.safe_load(f)