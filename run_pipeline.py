import os
import argparse
import logging
import shutil
from datetime import datetime
from data_pipeline.extract import extract_from_zip
from data_pipeline.load import load_dataset
from data_pipeline.rul import add_rul
from data_pipeline.save import save_dataset
from models.model_factory import build_model
from models.train import train
from models.train import train_final
from models.test import plot_errors, evaluate
from utils.config import load_config
from utils.reproducibility import set_global_seed
from utils.log import setup_log

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

root_dir = os.path.dirname(__file__)

parser = argparse.ArgumentParser()
parser.add_argument("--config",
                    type=str,
                    default="lstm_ref_version1.yaml",
                    help="Path to config file (default: lstm_ref_version1.yaml)")
args = parser.parse_args()
if ".yaml" not in args.config:
    args.config = args.config + ".yaml"
cfg = load_config(args.config)

def main():
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = os.path.join(root_dir, "runs", run_name)
    os.makedirs(run_dir, exist_ok = False)

    setup_log(run_dir)

    logging.info("Copying reference config file...")
    shutil.copy(os.path.join(root_dir, "configs", args.config),
                os.path.join(run_dir, run_name + "_ref.yaml"))

    logging.info(f"Setting global randomization seed as {cfg["data"]["rand_seed"]}...")
    set_global_seed(cfg["data"]["rand_seed"])

    extract_from_zip()

    for file in cfg["data"]["files"]:
        if cfg["data"]["rebuild"]:
            logging.info(f"Building {file} processed dataset...")
            dataset = load_dataset(file, cfg)
            dataset = add_rul(dataset, cfg)
            save_dataset(dataset, file)
        else:
            logging.info(f"Loading {file} processed dataset...")
            train_path = os.path.join(root_dir, "data", "processed", file, "train.parquet")
            test_path = os.path.join(root_dir, "data", "processed", file, "test.parquet")
            if not os.path.exists(train_path) or not os.path.exists(test_path):
                logging.info(f"{file} processed dataset not found. Building {file} processed dataset...")
                dataset = load_dataset(file, cfg)
                dataset = add_rul(dataset, cfg)
                save_dataset(dataset, file)

    model = build_model(cfg)

    plots_dir = os.path.join(run_dir, "plots")
    os.makedirs(plots_dir, exist_ok = True)

    train_final(model, run_dir, cfg)

    evaluate(model, run_dir, cfg)
    plot_errors(model, plots_dir, cfg)

if __name__ == "__main__":
    main()