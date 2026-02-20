import os
import logging

def setup_log(run_dir):
    log_file = os.path.join(run_dir, "pipeline.log")

    formatter = logging.Formatter("%(asctime)s | %(name)s | %(filename)s:%(funcName)s:%(lineno)d | %(levelname)s | %(message)s")

    fileHandler = logging.FileHandler(log_file)
    fileHandler.setFormatter(formatter)

    streamHandler = logging.StreamHandler()
    streamHandler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.addHandler(fileHandler)
    root_logger.addHandler(streamHandler)