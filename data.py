"""tf.data pipeline for (left crops, right crops, landmarks) sequences."""
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

import config as C

AUTOTUNE = tf.data.AUTOTUNE
L_PRESENT, R_PRESENT = C.HAND_DIM - 1, 2 * C.HAND_DIM - 1


def _layout_masks():
    hand = np.zeros((C.HAND_DIM, 3), np.float32)
    hand[0:42:2, 0] = 1
    hand[1:42:2, 1] = 1
    hand[-1, 2] = 1
    pose = np.zeros((len(C.POSE_IDS) * 2, 3), np.float32)
    pose[0::2, 0] = 1
    pose[1::2, 1] = 1
    m = np.concatenate([hand, hand, pose])
    return tuple(tf.constant(m[:, i]) for i in range(3))


BODY_X, BODY_Y, PRESENCE = _layout_masks()


def load_meta(tfrecord_dir):
    return json.loads((Path(tfrecord_dir) / "dataset_stats.json").read_text())


def _parser(stored_frames, stored_crop):
    spec = {
        "left" : tf.io.FixedLenFeature([stored_frames], tf.string),
        "right": tf.io.FixedLenFeature([stored_frames], tf.string),
        "landmarks": tf.io.FixedLenFeature([stored_frames * C.FEATURE_DIM], tf.float32),
        "label": tf.io.FixedLenFeature([], tf.int64),
    }

    def decode(jpegs):
        video = tf.map_fn(lambda b: tf.io.decode_jpeg(b, channels=3), jpegs,
                        fn_output_signature=tf.uint8)
        return tf.reshape(video, [stored_frames, stored_crop, stored_crop, 3])
    
    def parse(serialized):
        p = tf.io.parse_single_example(serialized, spec)
        return (decode(p["left"]), decode(p["right"]),
                tf.reshape(p["landmarks"], [stored_frames, C.FEATURE_DIM]),
                tf.cast(p["label"], tf.int32))
    
    return parse


def _temporal_indices(frames, stored, training):
    if training:
        window = tf.random.uniform([], frames, stored + 1, dtype=tf.int32)
        start = tf.random.uniform([], 0, stored - window + 1, dtype=tf.int32)
    else:
        window, start = stored, 0
    pos = tf.linspace(0.0, tf.cast(window - 1, tf.float32), frames)
    return start + tf.cast(tf.round(pos), tf.int32)


def _crop_view(video, size, training):
    stored = tf.shape(video)[1]
    if training:
        min_crop = tf.cast(tf.cast(stored, tf.float32) * 0.8, tf.int32)
        crop = tf.random.uniform([], min_crop, stored + 1, dtype=tf.int32)
        oy = tf.random.uniform([], 0, stored - crop + 1, dtype=tf.int32)
        ox = tf.random.uniform([], 0, stored - crop + 1, dtype=tf.int32)
    else:
        crop = tf.cast(tf.cast(stored, tf.float32) * C.EVAL_CROP_RATIO, tf.int32)
        oy = ox = (stored - crop) // 2
    video = tf.image.resize(video[:, oy:oy + crop, ox:ox + crop, :], [size, size]) / 255.0
    if training:
        low = tf.random.uniform([], 32, size + 1, dtype=tf.int32)
        video = tf.cond(tf.random.uniform([]) < 0.3,
                        lambda: tf.image.resize(tf.image.resize(video, [low, low]), [size, size]),
                        lambda: video)

        mean = tf.reduce_mean(video)
        video = ((video + tf.random.uniform([], -0.12, 0.12) - mean)
                * tf.random.uniform([], 0.85, 1.15) + mean)
        video = tf.clip_by_value(video, 0.0, 1.0)
    
    return video


def _augment_landmarks(lm):
    scale = tf.random.uniform([], 0.9, 1.1)
    dx = tf.random.uniform([], -0.1, 0.1)
    dy = tf.random.uniform([], -0.1, 0.1)
    lm = lm * (1.0 + (scale - 1.0) * (BODY_X + BODY_Y)) + dx * BODY_X + dy * BODY_Y
    return lm + tf.random.normal(tf.shape(lm), stddev=0.01) * (1.0 - PRESENCE)


def _drop(presence, rate=0.05):
    return presence * tf.cast(tf.random.uniform(tf.shape(presence)) >= rate, tf.float32)


def make_inputs(left, right, landmarks, frames, crop_size, training=False):
    """Stored-format clip (uint8 RGB crops [S,c,c,3], landmarks [S,D]) -> model inputs."""
    idx = _temporal_indices(frames, tf.shape(landmarks)[0], training)
    left, right, lm = tf.gather(left, idx), tf.gather(right, idx), tf.gather(landmarks, idx)
    pl, pr = lm[:, L_PRESENT], lm[:, R_PRESENT]
    if training:
        lm = _augment_landmarks(lm)
        pl, pr = _drop(pl), _drop(pr)
    mask = tf.concat([tf.tile(pl[:, None], [1, C.HAND_DIM]), tf.tile(pr[:, None], [1, C.HAND_DIM]),
                    tf.ones([frames, len(C.POSE_IDS) * 2])], axis=1)
    lm = lm * mask
    left = _crop_view(left, crop_size, training) * pl[:, None, None, None]
    right = _crop_view(right, crop_size, training) * pr[:, None, None, None]
    left.set_shape([frames, crop_size, crop_size, 3])
    right.set_shape([frames, crop_size, crop_size, 3])
    lm.set_shape([frames, C.FEATURE_DIM])

    return {"left_hand": left, "right_hand": right, "landmarks": lm}


def build_dataset(tfrecord_dir, split, num_classes, batch_size, *, frames,
                  crop_size, stored_frames, stored_crop, training=False,
                  class_weights=None, shuffle_buffer=512):
    files = sorted(tf.io.gfile.glob(str(Path(tfrecord_dir) / split / "*.tfrecord")))
    if not files:
        raise FileNotFoundError(f"No TFRecords for split '{split}' in {tfrecord_dir}")

    if training:
        ds = tf.data.Dataset.from_tensor_slices(files).shuffle(len(files))
        ds = ds.interleave(tf.data.TFRecordDataset, cycle_length=min(8, len(files)),
                           num_parallel_calls=AUTOTUNE)
        ds = ds.shuffle(shuffle_buffer)     # shuffle raw bytes: cheap on RAM
        options = tf.data.Options()
        options.deterministic = False
        ds = ds.with_options(options)
    else:
        ds = tf.data.TFRecordDataset(files, num_parallel_reads=AUTOTUNE)

    ds = ds.map(_parser(stored_frames, stored_crop), num_parallel_calls=AUTOTUNE)

    weights = None if class_weights is None else tf.constant(class_weights, tf.float32)

    def finalize(left, right, lm, label):
        inputs = make_inputs(left, right, lm, frames, crop_size, training)
        target = tf.one_hot(label, num_classes)
        return (input, target) if weights is None else (inputs, target, tf.gather(weights, label))

    ds = ds.map(finalize, num_parallel_calls=AUTOTUNE)

    return ds.batch(batch_size, drop_remainder=training).prefetch(AUTOTUNE)


def balanced_class_weights(train_counts, classes):
    counts = np.array([max(1, train_counts.get(c, 0)) for c in classes], np.float32)
    return (counts.sum() / (len(classes) * counts)).astype(np.float32)
