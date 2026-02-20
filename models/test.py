import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import logging
import numpy as np
import matplotlib.pyplot as plt
import json
import tensorflow as tf
from data_pipeline.preprocess import preprocess_dataset, generate_windows
from models.custom_objects.weighted_mae import Weighted_MAE
from models.custom_objects.asymmetric_huber_loss import Asymmetric_Huber_Loss
from models.custom_objects.feature_slice_layer import FeatureSliceLayer
from models.custom_objects.sensor_selection_layer import SensorSelectionLayer

logger = logging.getLogger(__name__)

plt.ioff()

def evaluate(model, run_dir, config):
    logger.info("Beginning to evaluate model on testing data...")

    eval_data = {}

    for file in config["data"]["files"]:
        logger.info(f"Evaluating model on file {file} testing data...")

        df_test = preprocess_dataset(file, config)["test"]
        test_windows = generate_windows(df_test, config, training = False)

        metrics = model.evaluate(test_windows, return_dict = True, verbose = 0)

        file_eval_data = {"size" : int(tf.data.experimental.cardinality(test_windows).numpy())}
        for metric, value in metrics.items():
            logger.info(f"{metric}: {value}")
            file_eval_data[metric] = float(value)

        eval_data[file] = file_eval_data
        logger.info(f"File {file} evaluation complete")

    logger.info("Finishing evaluating model on testing data and saving results...")
    with open(os.path.join(run_dir, "evaluation.json"), "w") as f:
        json.dump(eval_data, f, indent = 2)

def plot_errors(model, plots_dir, config):
    logger.info("Beginning to measure and plot prediction errors...")
    window_size = model.input.shape[1]

    for file in config["data"]["files"]:
        logger.info(f"Analyzing file {file}...")

        fig, ax = plt.subplots()
        df = preprocess_dataset(file, config)["test"]
        for _,engine_df in df.groupby("unit_id"):
            engine_features = engine_df.drop(columns = ["unit_id", "cycle", "rul"]).to_numpy()
            if len(engine_features) <= window_size:
                continue

            engine_windows = np.lib.stride_tricks.sliding_window_view(engine_features,
                                                                      (window_size, engine_features.shape[1]))
            engine_windows = engine_windows.reshape(-1, window_size, engine_features.shape[1])

            true_targets = engine_df["rul"].iloc[window_size - 1:].to_numpy()
            pred_errors = model.predict(engine_windows, verbose = 0).reshape(-1) - true_targets
            ax.plot(true_targets, pred_errors, alpha = 0.3)

        ax.plot([0, config["data"]["max_rul"]], [0, 0], color = "black")
        ax.set_title(f"Model Prediction Error vs True RUL ({file})")
        ax.set_xlabel("True RUL")
        ax.set_ylabel("Prediction Error")
        fig.savefig(os.path.join(plots_dir, f"Prediction_Error({file}).png"),
                    bbox_inches = "tight")
        logger.info(f"Prediction Error Analysis for file {file} complete")
    logger.info("Finishing plotting prediction errors...")