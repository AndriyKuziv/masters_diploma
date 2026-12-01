"""R(2+1)D CNN encoder + bidirectional RNN with temporal attention pooling."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

import config as C

try:
    register = keras.saving.register_keras_serializable
except AttributeError:  # TF < 2.13
    register = keras.utils.register_keras_serializable


@register(package="als")
class TemporalDifference(layers.Layer):
    """[B,T,D] -> [B,T,2D]: features plus their frame-to-frame velocity."""

    def call(self, x):
        vel = tf.concat([tf.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], axis=1)
        return tf.concat([x, vel], axis=-1)
    
    def compute_output_shape(self, input_shape):
        return (*input_shape[:-1], input_shape[-1] * 2)


@register(package="asl")
class Conv2Plus1D(layers.Layer):
    """3D convolution factorized into a spatial then a temporal convolution."""

    def __init__(self, filters, kernel_size=(3, 3, 3), strides=(1, 1, 1), **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.kernel_size = kernel_size
        self.strides = tuple(strides)
        t, h, w = self.kernel_size
        st, sh, sw = self.strides
        self.spatial = layers.Conv3D(filters, (1, h, w), strides=(1, sh, sw),
                                     padding="same", use_bias=False)
        self.bn = layers.BatchNormalization()
        self.act = layers.Activation("relu")
        self.temporal = layers.Conv3D(filters, (t, 1, 1), strides=(st, 1, 1),
                                      padding="same", use_bias=False)

    def call(self, x, training=None):
        x = self.act(self.bn(self.spatial(x), training=training))
        return self.temporal

    def get_config(self):
        cfg = super().get_config()
        cfg.update(filters=self.filters, kernel_size=self.kernel_size,
                   strides=self.strides)
        return cfg


@register(package="asl")
class Residual2Plus1D(layers.Layer):
    def __init__(self, filters, strides=(1, 1, 1), project=False, **kwargs):
        super().__init__(**kwargs)
        self.filters = filters
        self.strides = tuple(strides)
        self.project = project
        self.conv1 = Conv2Plus1D(filters, (3, 3, 3), self.strides)
        self.bn1 = layers.BatchNormalization()
        self.act1 = layers.Activation("relu")
        self.conv2 = Conv2Plus1D(filters, (3, 3, 3), (1, 1, 1))
        self.bn2 = layers.BatchNormalization()
        self.out_act = layers.Activation("relu")
        if project:
            self.shortcut = layers.Conv3D(filters, 1, strides=self.strides,
                                          padding="same", use_bias=False)
            self.shortcut_bn = layers.BatchNormalization()

    def call(self, x, training=None):
        skip = x
        if self.project:
            skip = self.shortcut_bn(self.shortcut(x), training=training)
        y = self.act1(self.bn1(self.conv1(x, training=training), training=training))
        y = self.bn2(self.conv2(y, training=training), training=training)

        return self.out_act(y + skip)

    def get_config(self):
        cfg = super().get_config()
        cfg.update(filters=self.filters, strides=self.strides, project=self.project)
        return cfg


@register(package="asl")
class SpatialGlobalPool(layers.Layer):
    """[B, T, H, W, C] -> [B, T, C]: one descriptor per frame for the RNN."""

    def call(self, x):
        return tf.reduce_mean(x, axis=[2, 3])

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[1], input_shape[4])


@register(package="asl")
class AttentionPooling(layers.Layer):
    def __init__(self, units=128, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.hidden = layers.Dense(units, activation="tanh")
        self.score = layers.Dense(1)

    def build(self, input_shape):
        self.hidden.build(input_shape)
        self.score.build(list(input_shape[:-1]) + [self.units])
        super().build(input_shape)

    def call(self, x):
        scores = tf.cast(self.score(self.hidden(x)), tf.float32)
        weights = tf.cast(tf.nn.softmax(scores, axis=1), x.dtype)
        return tf.reduce_sum(weights * x, axis=1)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], input_shape[2])

    def get_config(self):
        cfg = super().get_config()
        cfg.update(units=self.units)
        return cfg


def _r2plus1d_encoder(x, width):
    x = Conv2Plus1D(width, (3, 7, 7), (1, 2, 2), name="stem")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPool3D((1, 3, 3), strides=(1, 2, 2), padding="same")(x)
    stages = [(width, (1, 1, 1)), (width * 2, (1, 2, 2)),
              (width * 4, (1, 2, 2)), (width * 8, (1, 2, 2))]

    for i, (filters, strides) in enumerate(stages):
        x = Residual2Plus1D(filters, strides, project=True, name=f"res{i + 1}a")(x)
        x = Residual2Plus1D(filters, (1, 1, 1), project=False, name=f"res{i + 1}b")(x)

    return SpatialGlobalPool(name="frame_features")(x)


def _tiny2d_block(filters):
    return keras.Sequential([
        layers.Conv2D(filters, 3, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Conv2D(filters, 3, padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPool2D(2),
    ])


def _tiny2d_encoder(x, width):
    """Per-frame 2D CNN, weights shared across time; no 3D/temporal convs at all."""
    frame_net = keras.Sequential([
        _tiny2d_block(width),           # 112 -> 56
        _tiny2d_block(width * 2),       # 56 -> 28
        _tiny2d_block(width * 4),       # 28 -> 14
        _tiny2d_block(width * 4),       # 14 -> 7
        layers.GlobalAveragePooling2D(),
    ], name="tiny2d_frame_net")
    return layers.TimeDistributed(frame_net, name="td_tiny2d")(x)


def _conv_bn(x, filters, strides=1):
    x = layers.Conv2D(filters, 3, strides=strides, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    return layers.Activation("relu")(x)


def hand_encoder(crop_size, width):
    inp = keras.Input((crop_size, crop_size, 3))
    x = layers.Rescaling(2.0, offset=-1.0)(inp)
    x = _conv_bn(x, width, strides=2)
    for filters in (width, width * 2, width * 4, width * 4):
        x = _conv_bn(x, filters)
        x = _conv_bn(x, filters)
        x = layers.MaxPool2D(2)(x)
    x = layers.GlobalAveragePooling2D()(x)
    return keras.Model(inp, x, name="hand_cnn")


def build_model(num_classes, *, frames=24, crop_size=96, width=32, rnn_type="gru",
                rnn_units=128, rnn_layers=1, dropout=0.5):
    left = keras.Input((frames, crop_size, crop_size, 3), name="left_hand")
    right = keras.Input((frames, crop_size, crop_size, 3), name="right_hand")
    landmarks = keras.Input((frames, C.FEATURE_DIM), name="landmarks")

    td_hand = layers.TimeDistributed(hand_encoder(crop_size, width), name="td_hand_cnn")
    left_feat, right_feat = td_hand(left), td_hand(right)

    motion = TemporalDifference(name="velocity")(landmarks)
    motion = layers.Dense(128, activation="relu")(motion)
    motion = layers.Dense(128, activation="relu")(motion)

    x = layers.Concatenate(name="fusion")([left_feat, right_feat, motion])
    x = layers.Dense(256, activation="relu")(x)
    x = layers.LayerNormalization()(x)
    x = layers.Dropout(0.3)(x)

    rnn_cls = layers.GRU if rnn_type == "gru" else layers.LSTM
    for i in range(rnn_layers):
        x = layers.Bidirectional(rnn_cls(rnn_units, return_sequences=True),
                                name=f"bi_{rnn_type}_{i + 1}")(x)
        x = layers.LayerNormalization()(x)
        x = layers.Dropout(0.2)(x)

    x = AttentionPooling(128, name="temporal_attention")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32",
                        name="predictions")(x)

    return keras.Model({"left_hand": left, "right_hand": right, "landmarks": landmarks},
                        outputs, name="asl_hands_cnn_rnn")

