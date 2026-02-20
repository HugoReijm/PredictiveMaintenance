import logging

logger = logging.getLogger(__name__)

def _add_train_rul(train_df, max_rul):
    """
    Adds a capped RUL to CMAPSS training data

    Args:
        train_df: pandas DataFrame with enforced schema containing training data
        max_rul: maximum RUL allowed before cap is applied

    Returns:
        dictionary of train, test, and rul pandas DataFrame with capped RUL
    """

    train_df = train_df.copy()

    failure_cycles = train_df.groupby("unit_id")["cycle"].max()
    train_df["failure_cycle"] = train_df["unit_id"].map(failure_cycles)

    train_df["rul"] = train_df["failure_cycle"] - train_df["cycle"]
    train_df["rul"] = train_df["rul"].clip(0, max_rul)

    return train_df.drop(columns = ["failure_cycle"])

def _add_test_rul(test_df, rul_df, max_rul):
    """
    Adds a capped RUL to CMAPSS testing data

    Args:
        test_df: pandas DataFrame with enforced schema containing testing data
        rul_df: pandas DataFrame with enforced schema containing rul data
        max_rul: maximum RUL allowed before cap is applied

    Returns:
        dictionary of train, test, and rul pandas DataFrame with added capped RUL
    """

    if not (isinstance(max_rul,float) or isinstance(max_rul,int)) or max_rul < 0:
        logger.error("RUL cap must be a positive integer or float")
        raise TypeError(f"RUL cap must be a positive integer or float")

    test_df = test_df.copy()

    rul_df = rul_df.copy()

    last_cycles = test_df.groupby("unit_id")["cycle"].max()
    rul_df.index = rul_df.index + 1
    test_df["failure_cycle"] = test_df["unit_id"].map(rul_df["rul"] + last_cycles)

    test_df["rul"] = test_df["failure_cycle"] - test_df["cycle"]
    test_df["rul"] = test_df["rul"].clip(0, max_rul)

    return test_df.drop(columns = ["failure_cycle"])

def add_rul(dataset, config):
    """
    Adds a capped RUL to CMAPSS training and testing data

    Args:
        dataset: dictionary of train, test, and rul pandas DataFrames
        config: config file to load, e.g. "lstm_ref_version1.yaml"

    Returns:
        dictionary of train and test pandas DataFrame with added capped RUL
    """

    logger.info("Adding capped RUL to training and testing raw dataset...")

    return {"train" : _add_train_rul(dataset["train"], config["data"]["max_rul"]),
            "test" :  _add_test_rul(dataset["test"], dataset["rul"], config["data"]["max_rul"])}