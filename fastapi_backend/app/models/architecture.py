"""
architecture.py — Keras model architecture.

This file reconstructs the EXACT model graph used during training so that
saved weights can be loaded without errors.  It mirrors the architecture
defined in the Streamlit app and must not be modified unless the training
pipeline changes.

Model: EfficientNetB3 backbone → CBAM attention → Dense head → ELM features
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess

from app.core.config import settings
from app.core.logging_config import get_logger

logger = get_logger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
#  Custom Keras Layers  (CBAM = Convolutional Block Attention Module)
#  Must be defined before building the model so Keras can serialise them.
# ─────────────────────────────────────────────────────────────────────────────

class ChannelAttention(layers.Layer):
    """
    Channel attention sub-module of CBAM.
    Applies both Global Average Pooling and Global Max Pooling,
    passes each through a shared MLP, and combines with sigmoid gating.
    """

    def __init__(self, channels: int, reduction: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.gap    = layers.GlobalAveragePooling2D()
        self.gmp    = layers.GlobalMaxPooling2D()
        self.dense1 = layers.Dense(max(channels // reduction, 1), activation="relu")
        self.dense2 = layers.Dense(channels, activation="sigmoid")

    def call(self, inputs):
        avg   = self.dense2(self.dense1(self.gap(inputs)))
        mx    = self.dense2(self.dense1(self.gmp(inputs)))
        # Reshape the scale vector to broadcast over spatial dims
        scale = tf.reshape(
            tf.nn.sigmoid(avg + mx),
            (-1, 1, 1, tf.shape(inputs)[-1])
        )
        return inputs * scale


class SpatialAttention(layers.Layer):
    """
    Spatial attention sub-module of CBAM.
    Concatenates channel-wise avg and max feature maps, then applies a
    7×7 conv with sigmoid to produce a spatial weight map.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.conv = layers.Conv2D(
            1, kernel_size=7, padding="same", activation="sigmoid"
        )

    def call(self, inputs):
        avg = tf.reduce_mean(inputs, axis=-1, keepdims=True)
        mx  = tf.reduce_max(inputs,  axis=-1, keepdims=True)
        return inputs * self.conv(tf.concat([avg, mx], axis=-1))


class CBAM(layers.Layer):
    """
    Full CBAM block: ChannelAttention → SpatialAttention (sequential).
    Reference: Woo et al., 2018 — "CBAM: Convolutional Block Attention Module"
    """

    def __init__(self, channels: int, reduction: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention()

    def call(self, inputs):
        return self.spatial(self.channel(inputs))


# ─────────────────────────────────────────────────────────────────────────────
#  Model Builder
# ─────────────────────────────────────────────────────────────────────────────

def build_model() -> tuple[tf.keras.Model, tf.keras.Model]:
    """
    Build and return two Keras models:
      1. cnn_model      — full classifier (input → softmax over 36 classes)
      2. feature_extractor — same network but output at the 256-D feature layer
                             (used by the ELM ensemble)

    Returns:
        (cnn_model, feature_extractor)
    """
    img_size = settings.IMG_SIZE
    n_classes = settings.NUM_CLASSES

    logger.info("Building EfficientNetB3 + CBAM architecture (%d classes) …", n_classes)

    # ── Backbone ──────────────────────────────────────────────────────────────
    backbone = EfficientNetB3(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights=None,          # We load our own fine-tuned weights
    )
    backbone.trainable = True  # Weights are restored from checkpoint

    # ── Input → EfficientNet preprocessing (inside the graph) ─────────────────
    # NOTE: preprocess_input is called directly (no Lambda wrapper) to match
    # the training pipeline fix.  Input pixels should be raw [0, 255] float32.
    inp  = layers.Input(shape=(img_size, img_size, 3), name="input_images")
    x    = efficientnet_preprocess(inp)        # Normalises to EfficientNet range
    x    = backbone(x, training=False)         # Feature maps: (B, H, W, 1536)

    # ── CBAM attention block ──────────────────────────────────────────────────
    n_channels = backbone.output_shape[-1]     # 1536 for EfficientNetB3
    x    = CBAM(channels=n_channels, reduction=16, name="cbam")(x)

    # ── Classification head ───────────────────────────────────────────────────
    x    = layers.GlobalAveragePooling2D()(x)
    x    = layers.Dense(
               512, activation="relu",
               kernel_regularizer=regularizers.l2(1e-4)
           )(x)
    x    = layers.Dropout(0.5)(x)
    feat = layers.Dense(
               256, activation="relu",
               kernel_regularizer=regularizers.l2(1e-4),
               name="feature_vector"             # ELM reads from here
           )(x)
    x    = layers.Dropout(0.4)(feat)
    out  = layers.Dense(n_classes, activation="softmax")(x)

    # ── Build the two models ──────────────────────────────────────────────────
    cnn_model          = models.Model(inp, out,  name="EfficientNetB3_CBAM")
    feature_extractor  = models.Model(inp, feat, name="feature_extractor")

    logger.info(
        "Architecture built: total_params=%s",
        f"{cnn_model.count_params():,}"
    )
    return cnn_model, feature_extractor
