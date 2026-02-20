import tensorflow as tf

@tf.keras.utils.register_keras_serializable(package = "CustomPackage")
class Weighted_MAE(tf.keras.metrics.Metric):
    """
    A custom weighted MSE metric that lays more importance on
    late-life predictions through the use of an exponential distribution

    Args:
        None

    Returns:
        None
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.total = self.add_weight(name = "total", initializer = "zeros")
        self.count = self.add_weight(name = "count", initializer = "zeros")

    def update_state(self, y_true, y_pred, sample_weight = None):
        w = tf.exp(-y_true / 60.0)
        error = tf.abs(y_pred - y_true)
        self.total.assign_add(tf.reduce_sum(w * error))
        self.count.assign_add(tf.reduce_sum(w))

    def result(self):
        return self.total / self.count