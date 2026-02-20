import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import warnings
import logging
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
from models.custom_objects.feature_slice_layer import FeatureSliceLayer
from models.custom_objects.sensor_selection_layer import SensorSelectionLayer

logger = logging.getLogger(__name__)

def _choose_model(model_type, model_size):
    """
    Chooses what recurrent layer to use based on user input

    Args:
        model_type: type of recurrent layer to use
        model_size: size of layer to use

    Returns:
        tensorflow keras layer of specified requirements
    """

    if not isinstance(model_type, str):
        logger.error("Model type must be string")
        raise TypeError("Model type must be string")

    if model_type.lower() == "rnn":
        logger.info("This layer uses a simple RNN model...")
        return layers.RNN(model_size, return_sequences = False)
    if model_type.lower() == "gru":
        logger.info("This layer uses a GRU model...")
        return layers.GRU(model_size, return_sequences = False)
    if "lstm" in model_type.lower():
        if "b" in model_type.lower():
            logger.info("This layer uses a Bi-LSTM model...")
            return layers.Bidirectional(layers.LSTM(model_size, return_sequences = False))
        else:
            logger.info("This layer uses a LSTM model...")
            return layers.LSTM(model_size, return_sequences = False)
    else:
        logger.error(f"Model type {model_type} is not recognized")
        raise ValueError(f"Model type {model_type} is not recognized")

def _choose_regularizer(reg_type, reg_strength):
    """
    Chooses what regularizer for the feature selection gate to use based on user input

    Args:
        reg_type: type of regularizer to use
        reg_strength: strength of regularizer to use

    Returns:
        tensorflow keras regularizer of specified requirements
    """

    if not isinstance(reg_type, str):
        logger.error("Feature selection gate regularizer type must be string")
        raise TypeError("Feature selection gate regularizer type must be string")

    if not isinstance(reg_strength, float) or reg_strength < 0:
        logger.error(f"Feature selection gate regularizer strength must be a nonnegative float")
        raise TypeError(f"Feature selection gate Regularizer strength must be a nonnegative float")

    if "l1" in reg_type.lower():
        if "l2" in reg_type.lower():
            logger.info(f"This layer uses a L1L2 regularizer model with a strength of {reg_strength}...")
            return tf.keras.regularizers.L1L2(reg_strength)
        else:
            logger.info(f"This layer uses a L1 regularizer model with a strength of {reg_strength}...")
            return tf.keras.regularizers.L1(reg_strength)
    else:
        if "l2" in reg_type.lower():
            logger.info(f"This layer uses a L2 regularizer model with a strength of {reg_strength}...")
            return tf.keras.regularizers.L2(reg_strength)
        else:
            logger.error(f"Feature selection gate regularizer {reg_type} not recognized")
            ValueError(f"Feature selection gate regularizer {reg_type} not recognized")

def _choose_activation(activ_type):
    """
    Chooses what activation function for the dense layers to use based on user input

    Args:
        activ_type: type of activation function to use

    Returns:
        string of activation function to use
    """

    if not isinstance(activ_type, str):
        logger.error("Dense layer activation type must be string")
        raise TypeError("Dense layer activation type must be string")

    if activ_type.lower() == "elu":
        logger.info("This layer uses an ELU activation function...")
        return "elu"
    elif activ_type.lower() == "gelu":
        logger.info("This layer uses a GELU activation function...")
        return "gelu"
    elif activ_type.lower() == "linear":
        logger.info("This layer uses a linear activation function...")
        return "linear"
    elif "relu" in activ_type.lower():
        if "leaky" in activ_type.lower():
            logger.info("This layer uses a leaky ReLU activation function...")
            return "leaky_relu"
        else:
            logger.info("This layer uses a ReLU activation function...")
            return "relu"
    elif activ_type.lower() == "selu":
        logger.info("This layer uses a SELU activation function...")
        return "selu"
    elif activ_type.lower() == "sigmoid":
        logger.info("This layer uses a sigmoid  activation function...")
        return "sigmoid"
    elif activ_type.lower() == "tanh":
        logger.info("This layer uses a tanh activation function...")
        return "tanh"
    else:
        logger.warning(f"Dense layer activation function {activ_type} not recognized. Switching to Linear instead")
        warnings.warn(f"Dense layers activation function {activ_type} not recognized. Switching to Linear instead",
                      UserWarning)
        return "linear"

def build_model(config):
    """
    Buildings a recurrent model with the correct number of inputs.
    The model contains an input layer and a L1-regularized static feature
    selection layer that is used only on the sensor inputs.
    The system and sensor data are then concatenated and pass onto
    one hidden recurrent layer of a specified size, after which
    a layer normalization is applied.
    Then a number of dense hidden layers are added afterward, the size of which
    linearly decrease to just one. These layers have
    a 20% dropout to attempt to reduce overfitting, if necessary.

    Args:
        config: config file to load, e.g. "lstm_ref_version1.yaml"

    Returns:
        compiled recurrent model of the previously specified specifications
    """

    logger.info("Beginning to build model...")

    model_size = config["model"]["recurrent_layer"]["size"]
    if not isinstance(model_size, int) or model_size <= 0:
        logger.error("Recurrent layer size must be a positive integer")
        raise TypeError("Recurrent layer size must be a positive integer")

    window_size = config["model"]["window_size"]
    if not isinstance(window_size, int) or window_size <= 0:
        logger.error("Window size must be a positive integer")
        raise TypeError("Window size must be a positive integer")

    setting_size = config["data"]["setting_size"]
    if not isinstance(setting_size, int) or setting_size <= 0:
        logger.error("Setting size must be a positive integer")
        raise TypeError("Setting size must be a positive integer")

    sensor_size = config["data"]["sensor_size"]
    if not isinstance(sensor_size, int) or sensor_size <= 0:
        logger.error("Sensor size must be a positive integer")
        raise ValueError("Sensor size must be a positive integer")

    logger.info("Adding input layer...")

    inputs = Input(shape = (window_size, setting_size + sensor_size))
    x = inputs

    if not isinstance(config["model"]["sensor_selection"]["active"], bool):
        logger.error("Feature selection gate option must be boolean")
        raise TypeError("Feature selection gate option must be boolean")

    if config["model"]["sensor_selection"]["active"]:
        if not isinstance(config["model"]["feature_slicing"]["active"], bool):
            logger.error("Feature slicing gate option must be boolean")
            raise TypeError("Feature slicing gate option must be boolean")

        if config["model"]["feature_slicing"]["active"]:
            logger.info("Adding feature selection gate layer to sensor features...")

            settings = FeatureSliceLayer(0, setting_size,
                                         name = "settings_slice")(x)
            sensors = FeatureSliceLayer(setting_size, setting_size + sensor_size,
                                        name = "sensors_slice")(x)
            x = SensorSelectionLayer(sensor_size,
                                     _choose_regularizer(config["model"]["sensor_selection"]["regularizer"],
                                                         config["model"]["sensor_selection"]["strength"]))(sensors)
            x = layers.Concatenate(axis = -1)([settings, x])
        else:
            logger.info("Adding feature selection gate layer to all features...")
            x = SensorSelectionLayer(setting_size + sensor_size,
                                     _choose_regularizer(config["model"]["sensor_selection"]["regularizer"],
                                                         config["model"]["sensor_selection"]["strength"]))(x)

    if not isinstance(config["model"]["recurrent_layer"]["active"], bool):
        logger.error("Recurrent layer option must be boolean")
        raise TypeError("Recurrent layer option must be boolean")

    if config["model"]["recurrent_layer"]["active"]:
        logger.info(f"Adding recurrent layer with {model_size} nodes...")
        x = _choose_model(config["model"]["recurrent_layer"]["type"],
                          model_size)(x)
        logger.info("Adding layer normalization...")
        x = layers.LayerNormalization(axis = -1)(x)

    if (not isinstance(config["model"]["dense_layers"]["amount"], int)
            or config["model"]["dense_layers"]["amount"] <= 0):
        logger.error("Hidden dense layer amount must be a positive integer")
        raise TypeError("Hidden dense layer amount must be a positive integer")

    if not isinstance(config["model"]["dense_layers"]["dropout"]["active"], bool):
        logger.error("Dense layer dropout option must be boolean")
        raise TypeError("Dense layer dropout option must be boolean")

    if (not isinstance(config["model"]["dense_layers"]["dropout"]["rate"], float)
            or config["model"]["dense_layers"]["dropout"]["rate"] <= 0):
        logger.error("Dense layer dropout rate must be a positive float")

    if not config["model"]["recurrent_layer"]["active"]:
        logger.info(f"Recurrent layer omitted. Adding dense layer with {model_size} nodes instead...")
        x = layers.Dense(model_size,
                         activation = _choose_activation(config["model"]["dense_layers"]["activation"]))(x)
        if config["model"]["dense_layers"]["dropout"]["active"]:
            if model_size >= 10:
                logger.info(f"Applying dropout with a rate of {config["model"]["dense_layers"]["dropout"]["rate"]}...")
                x = layers.Dropout(config["model"]["dense_layers"]["dropout"]["rate"])(x)

    for i in range(1, config["model"]["dense_layers"]["amount"] + 1):
        layer_size = round(model_size - i * (model_size - 1)/(config["model"]["dense_layers"]["amount"] + 1))
        logger.info(f"Adding dense layer with {layer_size} nodes")
        x = layers.Dense(layer_size,
                         activation = _choose_activation(config["model"]["dense_layers"]["activation"]))(x)
        if config["model"]["dense_layers"]["dropout"]["active"]:
            if layer_size >= 10:
                logger.info(f"Applying dropout with a rate of {config["model"]["dense_layers"]["dropout"]["rate"]}...")
                x = layers.Dropout(config["model"]["dense_layers"]["dropout"]["rate"])(x)

    logger.info("Adding dense output layer with 1 node...")
    outputs = layers.Dense(1,
                           activation = _choose_activation(config["model"]["output_layer"]["activation"]))(x)
    model = Model(inputs = inputs, outputs = outputs)
    model.build(input_shape = (None, window_size, setting_size + sensor_size))
    logger.info("Finishing building model...")
    return model