import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import logging
import numpy as np
import pandas as pd
import tensorflow as tf

logger = logging.getLogger(__name__)

def _load_parquet(file):
    """
    Globally normalize the dataframe settings columns.

    Args:
        file: specific parquet file to load, e.g. "FD001"

    Returns:
        dictionary containing the pandas DataFrame data from the loaded parquet file
    """

    file_dir = os.path.join(os.path.dirname(__file__), "..", "data", "processed", file)
    if not os.path.exists(file_dir):
        logger.error(f"Processed data file directory {file_dir} not found")
        raise FileNotFoundError(f"Processed data file directory {file_dir} not found")

    training_file_path = os.path.join(file_dir, "train.parquet")
    if not os.path.isfile(training_file_path):
        logger.info(f"File {file}/train.parquet not found")
        raise FileNotFoundError(f"File {file}/train.parquet not found")
    train = pd.read_parquet(training_file_path)

    testing_file_path = os.path.join(file_dir, "test.parquet")
    if not os.path.isfile(testing_file_path):
        logger.info(f"File {file}/test.parquet not found")
        raise FileNotFoundError(f"File {file}/test.parquet not found")
    test = pd.read_parquet(testing_file_path)

    return {"train": train, "test": test}

def _scale_settings(df, config):
    """
    Globally normalize the dataframe settings columns.

    Args:
        df: pandas DataFrame to be normalized
        config: config file to load, e.g. "lstm_ref_version1.yaml"

    Returns:
        pandas DataFrame with the settings globally normalized
    """

    df = df.copy()

    for col in [f"op_setting_{i + 1}" for i in range(config["data"]["setting_size"])]:
        mean = df[col].mean()
        std = df[col].std()
        df[col] = (df[col] - mean) / (std + 1e-5)

    return df

def _scale_sensors(df, config):
    """
    Normalize the dataframe sensor columns per engine.

    Args:
        df: pandas DataFrame to be normalized
        config: config file to load, e.g. "lstm_ref_version1.yaml"

    Returns:
        pandas DataFrame with the sensors normalized per engine
    """

    df = df.copy()

    groups = df.groupby("unit_id")
    for col in [f"sensor_{i + 1}" for i in range(config["data"]["sensor_size"])]:
        mean = groups[col].transform("mean")
        std = groups[col].transform("std")
        df[col] = (df[col] - mean) / (std + 1e-5)

    return df

def _validation_split(train_df, val_ratio):
    """
    Randomly splits the train data into a training and validation set.

    Args:
        train_df: train pandas DataFrame
        val_ratio: ratio of data to be used for validation

    Returns:
        pandas DataFrames of the train data split into training and validation subsets
    """

    if not isinstance(val_ratio, float) or not (0 <= val_ratio <= 1):
        logger.error("Validation ratio must be float be between 0 and 1")
        raise TypeError(f"Validation ratio must be float be between 0 and 1")

    engine_ids = train_df["unit_id"].unique()
    val_engine_ids = np.random.choice(engine_ids,
                                      size = round(len(engine_ids) * val_ratio),
                                      replace = False)

    is_val = train_df["unit_id"].isin(val_engine_ids)
    train_split = train_df.loc[~is_val].reset_index(drop = True)
    val_split = train_df.loc[is_val].reset_index(drop = True)

    return train_split, val_split

def preprocess_dataset(file, config):
    """
    Normalizes features of CMAPSS training and testing data so that the data follows
    a standard normal distribution. Then also splits the train data into training
    and validation subsets

    Args:
        file: specific file to load, e.g. "FD001"
        config: config file to load, e.g. "lstm_ref_version1.yaml"

    Returns:
        dictionary of the normalized features and targets of the train, validation,
        and test pandas DataFrames
    """

    logger.info(f"Beginning to process {file} training and testing dataset")

    if not isinstance(config["data"]["setting_size"], int) or config["data"]["setting_size"] < 0:
        logger.error(f"Settings size must be a positive integer")
        raise TypeError(f"Settings size must be a positive integer")
    if not isinstance(config["data"]["sensor_size"], int) or config["data"]["sensor_size"] < 0:
        logger.error(f"Sensors size must be a positive integer")
        raise TypeError(f"Sensors size must be a positive integer")

    feature_cols = [f"op_setting_{i + 1}" for i in range(config["data"]["setting_size"])]
    feature_cols += [f"sensor_{i + 1}" for i in range(config["data"]["sensor_size"])]

    dataset = _load_parquet(file)

    if not all(col in dataset["test"].columns for col in feature_cols):
        logger.error(f"Not all columns present in {file} testing DataFrame")
        raise AttributeError(f"Not all columns present in {file} testing DataFrame")

    logger.info(f"Globally normalizing settings...")
    logger.info(f"Normalizing sensors per engine...")
    train_scaled = _scale_settings(dataset["train"], config)
    train_scaled = _scale_sensors(train_scaled, config)
    test_scaled = _scale_settings(dataset["test"], config)
    test_scaled = _scale_sensors(test_scaled, config)

    logger.info("Randomly splitting train data into training and validation subsets...")
    train_split, val = _validation_split(train_scaled, config["data"]["val_ratio"])

    logger.info(f"Finishing processing {file} training and testing dataset")

    return {"train": train_split,
            "val": val,
            "test": test_scaled}

def preprocess_all_datasets(config):
    """
    Normalizes features of all CMAPSS training and testing data available so that
    the data follows a standard normal distribution.

    Args:

    Returns:
        dictionary of the normalized features and targets of all the train
        and test pandas DataFrames available
    """

    logger.info(f"Beginning to process all training and testing datasets")

    if not isinstance(config["data"]["setting_size"], int) or config["data"]["setting_size"] < 0:
        logger.error(f"Settings size must be a positive integer")
        raise TypeError(f"Settings size must be a positive integer")
    if not isinstance(config["data"]["sensor_size"], int) or config["data"]["sensor_size"] < 0:
        logger.error(f"Sensors size must be a positive integer")
        raise TypeError(f"Sensors size must be a positive integer")

    feature_cols = [f"op_setting_{i + 1}" for i in range(config["data"]["setting_size"])]
    feature_cols += [f"sensor_{i + 1}" for i in range(config["data"]["sensor_size"])]

    all_datasets = {"train": pd.DataFrame(columns = ["unit_id"] + feature_cols + ["rul"]),
                    "test": pd.DataFrame(columns = ["unit_id"] + feature_cols + ["rul"])}

    for file in config["data"]["files"]:
        dataset = _load_parquet(file)

        if not all(col in dataset["train"].columns for col in feature_cols):
            logger.error(f"Not all columns present in {file} training DataFrame")
            raise AttributeError(f"Not all columns present in {file} training DataFrame")
        if not all(col in dataset["test"].columns for col in feature_cols):
            logger.error(f"Not all columns present in {file} testing DataFrame")
            raise AttributeError(f"Not all columns present in {file} testing DataFrame")

        logger.info(f"Globally normalizing settings for file {file}...")
        logger.info(f"Normalizing sensors per engine for file {file}...")
        train_scaled = _scale_settings(dataset["train"], config)
        train_scaled = _scale_sensors(train_scaled, config)
        test_scaled = _scale_settings(dataset["test"], config)
        test_scaled = _scale_sensors(test_scaled, config)

        if all_datasets["train"].empty:
            all_datasets["train"] = train_scaled
        else:
            all_datasets["train"] = pd.concat([all_datasets["train"], train_scaled],
                                              ignore_index = True,
                                              axis = 0)
        if all_datasets["test"].empty:
            all_datasets["test"] = test_scaled
        else:
            all_datasets["test"] = pd.concat([all_datasets["test"], test_scaled],
                                             ignore_index = True,
                                             axis = 0)

    logger.info(f"Finishing processing all training and testing datasets")
    return all_datasets

def generate_windows(df, config, importance_weighing = True, training = True):
    """
    Lazily generates the striding views of a dataframe based on a window size.
    Can incorporate late-life importance weighing

    Args:
        df: training, validation, or testing pandas DataFrame
        config: config file to load, e.g. "lstm_ref_version1.yaml"
        importance_weighing: whether to weigh data according to late-life importance or not
        training: whether to generate training windows or testing windows

    Returns:
        list of the striding views of the DataFrame, split into features and targets
    """

    if not isinstance(config["data"]["setting_size"], int) or config["data"]["setting_size"] < 0:
        logger.error(f"Settings size must be a positive integer")
        raise TypeError(f"Settings size must be a positive integer")
    if not isinstance(config["data"]["sensor_size"], int) or config["data"]["sensor_size"] < 0:
        logger.error(f"Sensors size must be a positive integer")
        raise TypeError(f"Sensors size must be a positive integer")

    feature_cols = [f"op_setting_{i + 1}" for i in range(config["data"]["setting_size"])]
    feature_cols += [f"sensor_{i + 1}" for i in range(config["data"]["sensor_size"])]

    window_size = config["model"]["window_size"]

    logger.info("Setting up lazy data window generator...")
    X = df[feature_cols].to_numpy()
    Y = df["rul"].to_numpy()
    engine_intervals = [(engine_df.index[0], engine_df.index[-1]) for _, engine_df in df.groupby("unit_id")]

    def make_generator():
        def generator():
            for start, end in engine_intervals:
                if end - start + 1 < window_size:
                    continue
                for i in range(start + window_size - 1, end + 1):
                    yield X[i - window_size + 1: i + 1], Y[i:i+1]
        return generator

    ds = tf.data.Dataset.from_generator(make_generator(),
            output_signature = (
                tf.TensorSpec(shape = (window_size, 24), dtype = tf.float32),
                tf.TensorSpec(shape = (1,), dtype = tf.float32)))

    total_windows = sum(end - start + 1 - window_size + 1
                        for start, end in engine_intervals
                        if end - start + 1 >= window_size)
    ds = ds.apply(tf.data.experimental.assert_cardinality(total_windows))

    if importance_weighing and config["training"]["weighing"]["active"]:
        logger.info("Adding late-life importance weighting to data windows...")
        ds = ds.map(lambda x, y: (x, y, tf.exp(-y / 60.0)),
                    num_parallel_calls=tf.data.experimental.AUTOTUNE)
    if training:
        logger.info("Making training data windows repeatably generatable, (re)shufflable, and batchable...")
        ds = ds.repeat()
        ds = ds.shuffle(buffer_size = ((len(df) // len(df["unit_id"].unique())) - window_size) * 10,
                        reshuffle_each_iteration = True,
                        seed = config["data"]["rand_seed"])
        ds = ds.batch(config["training"]["batch_size"], drop_remainder = True).prefetch(tf.data.AUTOTUNE)
    else:
        logger.info("Making data windows batchable...")
        ds = ds.batch(config["training"]["batch_size"], drop_remainder = False)
    return ds