import tensorflow as tf

@tf.keras.utils.register_keras_serializable(package = "CustomPackage")
class FeatureSliceLayer(tf.keras.layers.Layer):
    def __init__(self, start, end, **kwargs):
        super().__init__(**kwargs)
        self.start = start
        self.end = end

    def call(self, inputs):
        return inputs[:, :, self.start:self.end]

    def get_config(self):
        config = super().get_config()
        config.update({"start": self.start,
                       "end": self.end})
        return config

    def compute_output_shape(self, input_shape):
        batch, timesteps, _ = input_shape
        return (batch, timesteps, self.end - self.start)