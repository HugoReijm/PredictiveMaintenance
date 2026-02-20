import os
import logging

logger = logging.getLogger(__name__)

def _save_file(df, category, file, save_dir):
    file_dir = os.path.join(save_dir, file)
    os.makedirs(file_dir, exist_ok = True)
    df.to_parquet(os.path.join(file_dir, f"{category}.parquet"), index = False)

def save_dataset(df, file):
    """
    Save CMAPSS train, test, and RUL files as parquet files.

    Args:
        df: pandas DataFrame with enforced schema
        file: specific train, test, and RUL file to save, e.g. "FD001"

    Returns:
        None
    """

    logger.info(f"Saving {file} training and testing dataset in data/processed/{file} directory...")

    save_dir = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
    if not os.path.exists(save_dir):
        logger.error(f"File directory {save_dir} not found")
        raise FileNotFoundError(f"File directory {save_dir} not found")

    if "train" in df.keys():
        _save_file(df["train"], "train", file, save_dir)
    else:
        logger.error("Training data not found in dataset")
        raise FileNotFoundError(f"Training data not found in dataset")

    if "test" in df.keys():
        _save_file(df["test"], "test", file, save_dir)
    else:
        logger.error("Testing data not found in dataset")
        raise FileNotFoundError(f"Testing data not found in dataset")