import tensorflow as tf

@tf.keras.utils.register_keras_serializable(package = "CustomPackage")
class SensorSelectionLayer(tf.keras.layers.Layer):
    def __init__(self, feature_size, regularizer, **kwargs):
        super().__init__(**kwargs)
        self.feature_size = feature_size
        self.regularizer = regularizer

    def build(self, input_shape):
        self.gates = self.add_weight(name = "static_features_gate",
                                     shape = (self.feature_size, ),
                                     initializer = "ones",
                                     regularizer = self.regularizer,
                                     trainable = True)

    def call(self, inputs):
        return self.gates * inputs

    def get_config(self):
        config = super().get_config()
        config.update({"feature_size": self.feature_size,
                       "regularizer": self.regularizer})
        return config

    def compute_output_shape(self, input_shape):
        batch, timesteps, _ = input_shape
        return (batch, timesteps, self.feature_size)