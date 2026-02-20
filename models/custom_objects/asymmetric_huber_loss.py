import tensorflow as tf

@tf.keras.utils.register_keras_serializable(package = "CustomPackage")
class Asymmetric_Huber_Loss(tf.keras.losses.Loss):
    def __init__(self, alpha = 2.0, delta = 5.0, **kwargs):
        """
        A custom asymmetric Huber loss function that adds alpha times
        as much loss to overpredicting than underpredicting

        Args:
            alpha: ratio of overpredicted to underpredicted loss assignment
            delta: determines the border where the loss function acts as
                MSE over abs(x) <= delta, and where the loss function acts as
                MAE over abs(x) > delta

        Returns:
            None
        """

        super().__init__(**kwargs)
        self.alpha = alpha
        self.delta = delta

    def call(self, y_true, y_pred):
        """
        Calls the custom asymmetric Huber loss function

        Args:
            y_true: true target value
            y_pred: predicted target value

        Returns:
            specific loss value
        """

        error = y_pred - y_true
        abs_error = tf.abs(error)

        huber_loss = tf.where(abs_error <= self.delta,
                              0.5 * abs_error ** 2,
                              self.delta * (abs_error - 0.5 * self.delta))
        asymmetric_huber = tf.where(error <= 0,
                                    huber_loss,
                                    self.alpha * huber_loss)
        return tf.reduce_mean(asymmetric_huber)