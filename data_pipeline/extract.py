import os
import logging
import zipfile

logger = logging.getLogger(__name__)

def extract_from_zip():
    """
    Extracts all raw C-MAPSS files from a zip file and into a data/raw/C-MAPSS/extracted directory.

    Args:
        None

    Returns:
        None
    """

    raw_dir = os.path.join(os.path.dirname(__file__),"..","data","raw","C-MAPSS")
    if not os.path.exists(raw_dir):
        logger.error(f"C-MAPSS raw data zip file not found at {raw_dir}")
        raise FileNotFoundError(f"File directory {raw_dir} not found")

    if len(os.listdir(raw_dir)) == 1:
        with zipfile.ZipFile(os.path.join(raw_dir,"CMAPSSData.zip"),"r") as zipref:
            logger.info(f"Extracting C-MAPSS raw data zip file into data/raw/C-MAPSS/extracted directory...")
            zipref.extractall(os.path.join(raw_dir,"extracted"))