import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import warnings
import logging
import matplotlib.pyplot as plt
import json
import tensorflow as tf
from tensorflow.keras import callbacks, losses, metrics, optimizers
from data_pipeline.preprocess import preprocess_dataset, preprocess_all_datasets, generate_windows
from models.custom_objects.asymmetric_huber_loss import Asymmetric_Huber_Loss
from models.custom_objects.weighted_mae import Weighted_MAE

logger = logging.getLogger(__name__)

plt.ioff()

def _count_steps(df, window_size):
    """
    Counts the steps needed to train through the entire inputted dataframe once, adjusting for windowing

    Args:
        df: Pandas dataframe used for training of the model
        window_size: size of the windows generated from the inputted dataframe

    Returns:
        steps needed to train through the entire inputted dataframe once, adjusting for windowing
    """

    if not isinstance(window_size,int) or window_size <= 0:
        logger.error(f"Window size must be a positive integer")
        raise TypeError("Window size must be a positive integer")

    return sum(max(0, len(engine_df) - window_size) for _, engine_df in df.groupby("unit_id"))

def _choose_optimizer(optim_type, learning_rate):
    """
    Chooses the tensorflow keras optimizer function the model should use during its training.
    Is based on user input

    Args:
        optim_type: type of learning optimizer function the model should use to train, if possible
        learning_rate: learning rate parameter that learning optimizer functions use

    Returns:
        tensorflow keras learning optimizer function
    """

    if not isinstance(learning_rate, float) or learning_rate <= 0:
        logger.error(f"Optimizer learning rate must be positive")
        raise TypeError("Optimizer learning rate must be positive")

    if optim_type.lower() == "adadelta":
        logger.info(f"This model trains using an Adadelta optimizer with a learning rate of {learning_rate}...")
        return optimizers.Adadelta(learning_rate = learning_rate)
    elif optim_type.lower() == "adam":
        logger.info(f"This model trains using an Adam optimizer with a learning rate of {learning_rate}...")
        return optimizers.Adam(learning_rate = learning_rate)
    elif optim_type.lower() == "nadam":
        logger.info(f"This model trains using an Nadam optimizer with a learning rate of {learning_rate}...")
        return optimizers.Nadam(learning_rate = learning_rate)
    elif optim_type.lower() == "rmsprop":
        logger.info(f"This model trains using an RMSProp optimizer with a learning rate of {learning_rate}...")
        return optimizers.RMSprop(learning_rate = learning_rate)
    elif optim_type.lower() == "sgd":
        logger.info(f"This model trains using an SGD optimizer with a learning rate of {learning_rate}...")
        return optimizers.SGD(learning_rate = learning_rate)
    else:
        logger.error(f"Optimizer {optim_type} not recognized")
        raise ValueError(f"Optimizer {optim_type} not recognized")

def _choose_loss(loss_type, loss_delta, loss_alpha):
    """
    Chooses the tensorflow keras loss function the model should use to track its progress
    through it's training. Is based on user input

    Args:
        loss_type: type of loss function the model should track, if possible
        loss_delta: delta parameter that some loss functions need (mostly Huber-like losses)
        loss_alpha: alpha parameter that some loss functions need (mostly custom Asymmetric Huber Loss)

    Returns:
        tensorflow keras loss function
    """

    if "huber" in loss_type.lower():
        if not isinstance(loss_delta, int) and not isinstance(loss_delta, float):
            logger.error(f"Loss delta must be a positive integer or float")
            raise TypeError("Loss delta must be a positive integer or float")
        elif loss_delta <= 0:
            logger.error(f"Loss delta must be a positive integer or float")
            raise TypeError("Loss delta must be a positive integer or float")

        if "asymm" in loss_type.lower():
            if not isinstance(loss_alpha, int) and not isinstance(loss_alpha, float):
                logger.error(f"Loss alpha must be a positive integer or float")
                raise TypeError("Loss alpha must be a positive integer or float")
            elif loss_alpha <= 0:
                logger.error(f"Loss alpha must be a positive integer or float")
                raise TypeError("Loss alpha must be a positive integer or float")

            logger.info(f"This model trains using a Asymmetric Huber Loss "
                         f"with a delta parameter of {loss_delta} "
                         f"and an overprediction scaling alpha parameter of {loss_alpha}...")
            return Asymmetric_Huber_Loss(alpha = loss_alpha, delta = loss_delta)
        else:
            logger.info(f"This model trains using a Huber Loss "
                         f"with a delta parameter of {loss_delta}...")
            return losses.Huber(delta = loss_delta)
    elif loss_type.lower() == "mae":
        logger.info("This model trains using a Mean Absolute Error Loss...")
        return losses.MAE()
    elif loss_type.lower() == "mse":
        logger.info("This model trains using a Mean Squared Error Loss...")
        return losses.MSE()
    else:
        logger.error(f"Loss {loss_type} is not recognized")
        raise ValueError(f"Loss {loss_type} is not recognized")

def _choose_metrics(metric_list):
    """
    Chooses the tensorflow keras metric functions the model should use to track its progress
    through it's training. Is based on an inputted list.

    Args:
        metric_list: list of metrics the model should track, if possible

    Returns:
        list of tensorflow keras metric functions
    """

    metric_objects = []
    for metric in metric_list:
        if metric.lower() == "mae":
            logger.info("This model tracks its Mean Absolute Error Metric during training...")
            metric_objects.append(metrics.MeanAbsoluteError())
        elif metric.lower() == "mse":
            logger.info("This model tracks its a Mean Square Error Metric during training...")
            metric_objects.append(metrics.MeanSquaredError())
        elif metric.lower() == "rmse":
            logger.info("This model tracks its a Root Mean Square Error Metric during training...")
            metric_objects.append(metrics.RootMeanSquaredError())
        elif metric.lower() == "weighted_mae":
            logger.info("This model tracks its a Late-Life Weighted Mean Absolute Error Metric during training...")
            metric_objects.append(Weighted_MAE())
        else:
            logger.warning(f"Metric {metric} not recognized. Ignoring this metric...")
            warnings.warn(f"Metric {metric} not recognized. Ignoring this metric...",UserWarning)
    if len(metric_objects) == 0:
        logger.info("No metrics found. Adding Mean Absolute Error Metric for the model to track...")
        return [metrics.MeanAbsoluteError()]
    return metric_objects

def train(model, file, config):
    """
    Trains a simple RNN model on the data contained in a specific parquet file.

    Args:
        model: compiled RNN model to be trained
        file: specific parquet file to process and use for training, e.g. "FD001"
        config: config file to load, e.g. "lstm_ref_version1.yaml"

    Returns:
        dictionary containing the history of the training
    """

    window_size = model.input_shape[1]

    if file not in config["data"]["files"]:
        logger.error(f"File {file} does not exist")
        raise FileNotFoundError(f"File {file} does not exist")

    dataset = preprocess_dataset(file, config)

    train_windows = generate_windows(dataset["train"], config)
    if (tf.data.experimental.cardinality(train_windows) != tf.data.experimental.INFINITE_CARDINALITY).numpy():
        logger.error(f"Windowed training dataset in {file} does not repeat")
        raise ValueError(f"Windowed training dataset in {file} does not repeat")

    val_windows = generate_windows(dataset["val"], config, importance_weighing = False)
    if (tf.data.experimental.cardinality(val_windows) != tf.data.experimental.INFINITE_CARDINALITY).numpy():
        logger.error(f"Windowed validation dataset in {file} does not repeat")
        raise ValueError(f"Windowed validation dataset in {file} does not repeat")

    logger.info("Compiling model for training...")
    model.compile(optimizer = _choose_optimizer(config["training"]["optimizer"]["type"],
                                                config["training"]["optimizer"]["learning_rate"]),
                  loss = _choose_loss(config["training"]["loss"]["type"],
                                      config["training"]["loss"]["delta"],
                                      config["training"]["loss"]["alpha"]),
                  metrics = _choose_metrics(config["training"]["metrics"])
                  )

    if not isinstance(config["training"]["epochs"], int) or config["training"]["epochs"] <= 0:
        logger.error(f"Training epochs must be a positive integer")
        raise TypeError(f"Training epochs must be a positive integer")

    if not isinstance(config["training"]["batch_size"], int) or config["training"]["batch_size"] <= 0:
        logger.error(f"Training batch size must be a positive integer")
        raise TypeError(f"Training batch size must be a positive integer")

    if (not isinstance(config["training"]["early_stopping"]["min_delta"], float)
            or config["training"]["early_stopping"]["min_delta"] <= 0):
        logger.error(f"Training callback min_delta must a positive float")
        raise TypeError(f"Training callback min_delta must a positive float")

    if (not isinstance(config["training"]["early_stopping"]["patience"], int)
            or config["training"]["early_stopping"]["patience"] < 0):
        logger.error("Training callback patience must be a nonnegative float")
        raise TypeError(f"Training callback patience must be a nonnegative float")

    if config["training"]["early_stopping"]["mode"] not in ["min","auto"]:
        logger.error("Callback mode must be an acceptable mode")
        raise TypeError(f"Callback mode must be an acceptable mode")

    logger.info(f"Starting model training over {config["training"]["epochs"]} epochs...")
    history = model.fit(train_windows,
                        validation_data = val_windows,
                        epochs = config["training"]["epochs"],
                        steps_per_epoch = _count_steps(dataset["train"], window_size) // config["training"]["batch_size"],
                        validation_steps = _count_steps(dataset["val"], window_size) // config["training"]["batch_size"],
                        callbacks = [callbacks.EarlyStopping(
                            monitor = "val_loss",
                            min_delta = config["training"]["early_stopping"]["min_delta"],
                            patience = config["training"]["early_stopping"]["patience"],
                            mode = config["training"]["early_stopping"]["mode"],
                            restore_best_weights = True)])

    logger.info(f"Training complete. Plotting results...")
    fig1, ax1 = plt.subplots()
    for track, values in history.history.items():
        if "loss" not in track:
            ax1.plot(values, label = track)
    ax1.set_title(f"Model Metrics per Epoch Trained ({file})")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Metric Value")
    ax1.legend(title = "Metrics", loc="upper right")

    fig2, ax2 = plt.subplots()
    sensors = [f"{i+1}" for i in range(config["data"]["sensor_size"])]
    sensor_gates = model.get_layer("sensor_selection_layer").get_weights()[0]
    ax2.bar(sensors, sensor_gates)
    ax2.set_title(f"Static Sensor Selection Gate Weights")
    ax2.set_xlabel("Sensors")
    ax2.set_ylabel("Weights")

    plt.show()

def train_final(model, run_dir, config):
    """
    Trains a simple RNN model on the data contained in a specific parquet file.

    Args:
        model: compiled RNN model to be trained
        run_dir: directory to save checkpoints and logs for run
        config: config file to load, e.g. "lstm_ref_version1.yaml"

    Returns:
        None
    """

    if not os.path.exists(run_dir):
        logger.error(f"Directory {run_dir} does not exist")
        raise FileNotFoundError(f"Directory {run_dir} does not exist")

    window_size = model.input_shape[1]

    dataset = preprocess_all_datasets(config)

    train_windows = generate_windows(dataset["train"], config)
    if (tf.data.experimental.cardinality(train_windows) != tf.data.experimental.INFINITE_CARDINALITY).numpy():
        logger.error(f"Windowed training dataset over all files does not repeat")
        raise ValueError(f"Windowed training dataset over all files does not repeat")

    logger.info("Compiling model for training...")
    model.compile(optimizer = _choose_optimizer(config["training"]["optimizer"]["type"],
                                                config["training"]["optimizer"]["learning_rate"]),
                  loss = _choose_loss(config["training"]["loss"]["type"],
                                      config["training"]["loss"]["delta"],
                                      config["training"]["loss"]["alpha"]),
                  metrics = _choose_metrics(config["training"]["metrics"])
                  )

    if not isinstance(config["training"]["epochs"], int) or config["training"]["epochs"] <= 0:
        logger.error(f"Training epochs must be a positive integer")
        raise TypeError(f"Training epochs must be a positive integer")

    if not isinstance(config["training"]["batch_size"], int) or config["training"]["batch_size"] <= 0:
        logger.error(f"Training batch size must be a positive integer")
        raise TypeError(f"Training batch size must be a positive integer")

    if (not isinstance(config["training"]["early_stopping"]["min_delta"], float)
            or config["training"]["early_stopping"]["min_delta"] <= 0):
        logger.error(f"Training callback min_delta must a positive float")
        raise TypeError(f"Training callback min_delta must a positive float")

    if (not isinstance(config["training"]["early_stopping"]["patience"], int)
            or config["training"]["early_stopping"]["patience"] < 0):
        logger.error("Training callback patience must be a nonnegative float")
        raise TypeError(f"Training callback patience must be a nonnegative float")

    if config["training"]["early_stopping"]["mode"] not in ["min", "auto"]:
        logger.error("Callback mode must be an acceptable mode")
        raise TypeError(f"Callback mode must be an acceptable mode")

    logger.info(f"Starting model training over {config["training"]["epochs"]} epochs...")
    history = model.fit(train_windows,
                        epochs = config["training"]["epochs"],
                        steps_per_epoch = _count_steps(dataset["train"], window_size) // config["training"]["batch_size"],
                        callbacks = [callbacks.EarlyStopping(
                            monitor = "loss",
                            min_delta = config["training"]["early_stopping"]["min_delta"],
                            patience = config["training"]["early_stopping"]["patience"],
                            mode = config["training"]["early_stopping"]["mode"],
                            restore_best_weights = True)])

    logger.info(f"Training complete. Saving model and history...")
    model.save(os.path.join(run_dir, f"model.keras"))
    with open(os.path.join(run_dir, "history.json"), "w") as f:
        json.dump(history.history, f, indent = 2)

    logger.info("Plotting and saving results...")
    fig1, ax1 = plt.subplots()
    for track, values in history.history.items():
        if "loss" not in track:
            ax1.plot([i + 1 for i in range(len(values))],
                     values, label = track)
    ax1.set_title(f"Model Metrics per Epoch Trained")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Metric Value")
    ax1.legend(title = "Metrics", loc="upper right")
    fig1.savefig(os.path.join(run_dir, "plots", f"Metrics_Per_Epoch.png"),
                 bbox_inches = "tight")

    fig2, ax2 = plt.subplots()
    ax2.bar([i + 1 for i in range(config["data"]["sensor_size"])],
            model.get_layer("sensor_selection_layer").get_weights()[0])
    ax2.set_title(f"Static Sensor Selection Gate Weights")
    ax2.set_xlabel("Sensors")
    ax2.set_ylabel("Weights")
    fig2.savefig(os.path.join(run_dir, "plots", f"Sensor_Selection_Weights.png"),
                 bbox_inches = "tight")