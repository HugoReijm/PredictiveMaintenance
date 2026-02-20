import os
import logging
import pandas as pd

logger = logging.getLogger(__name__)

def _load_train_or_test(file_dir, columns):
    """
    Loads a raw C-MAPSS train or test file from the data/raw/C-MAPSS/extracted directory
    into a pandas dataframe.

    Args:
        file_dir: specific test or train file path
        columns: list of setting and sensor column names to be loaded in

    Returns:
        pandas DataFrame containing specified columns
    """

    df = pd.read_csv(file_dir,
                     sep = r"\s+",
                     header = None,
                     index_col = False,
                     names = columns)
    return df

def _load_rul(file_dir):
    """
    Loads a raw C-MAPSS rul file from the data/raw/C-MAPSS/extracted directory
    into a pandas dataframe.

    Args:
        file_dir: specific rul file path

    Returns:
        pandas DataFrame containing rul column
    """

    df = pd.read_csv(file_dir,
                     header = None,
                     names = ["rul"])
    return df

def load_dataset(file, config):
    """
    Loads a C-MAPSS train, test, and rul files into separate pandas DataFrames.

    Args:
        file: specific train, test, and rul file to load, e.g. "FD001"
        config: config file to load, e.g. "lstm_ref_version1.yaml"

    Returns:
        dictionary of pandas DataFrames with enforced schema
    """

    logger.info(f"Loading raw dataset from file {file}...")

    if not isinstance(config["data"]["setting_size"], int) or config["data"]["setting_size"] < 0:
        logger.error(f"Settings size must be a positive integer")
        raise TypeError(f"Settings size must be a positive integer")
    if not isinstance(config["data"]["sensor_size"], int) or config["data"]["sensor_size"] < 0:
        logger.error(f"Sensors size must be a positive integer")
        raise TypeError(f"Sensors size must be a positive integer")

    columns = ["unit_id", "cycle"] + [f"op_setting_{i + 1}" for i in range(config["data"]["setting_size"])]
    columns += [f"sensor_{i + 1}" for i in range(config["data"]["sensor_size"])]

    raw_dir = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "C-MAPSS", "extracted")
    if not os.path.exists(raw_dir):
        logger.error(f"C-MAPSS extracted raw directory {raw_dir} not found")
        raise FileNotFoundError(f"C-MAPSS extracted raw directory {raw_dir} not found")
    file_dirs = [os.path.join(raw_dir, f"{category}_{file}.txt") for category in ["train", "test", "RUL"]]
    for file_dir in file_dirs:
        if not os.path.isfile(file_dir):
            logger.error(f"File {file_dir} not found in {raw_dir}")
            raise FileNotFoundError(f"File {file_dir} not found in {raw_dir}")

    return {"train": _load_train_or_test(file_dirs[0], columns),
            "test": _load_train_or_test(file_dirs[1], columns),
            "rul": _load_rul(file_dirs[2])}