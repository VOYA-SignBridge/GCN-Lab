"""TensorFlow implementations of the Lab's three 42-hand-joint model families.

Inputs are already normalized 60 x 126 (or 60 x 84) VOYA features. These
models train from scratch; PyTorch weights are deliberately not reused.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from .graph import directed_hand_graph, hierarchical_hand_graph


def _hand_adjacencies(nodes: int, max_distance: int = 2) -> list[np.ndarray]:
    if nodes not in (42, 12):
        raise ValueError("Expected 42 joints or 12 hand parts")
    edges = []
    if nodes == 42:
        chains = ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12),
                  (0, 13, 14, 15, 16), (0, 17, 18, 19, 20))
        for offset in (0, 21):
            edges.extend((a + offset, b + offset) for chain in chains
                         for a, b in zip(chain[:-1], chain[1:]))
    else:
        edges = [(offset, offset + finger) for offset in (0, 6)
                 for finger in range(1, 6)]
    distances = np.full((nodes, nodes), np.inf)
    np.fill_diagonal(distances, 0)
    for a, b in edges:
        distances[a, b] = distances[b, a] = 1
    for middle in range(nodes):
        distances = np.minimum(distances, distances[:, middle, None] + distances[None, middle, :])
    result = []
    for hop in range(max_distance + 1):
        adjacency = (distances == hop).astype(np.float32)
        degree = np.power(adjacency.sum(axis=1) + 1e-6, -0.5)
        result.append((degree[:, None] * adjacency * degree[None, :]).astype(np.float32))
    return result


def _pooling() -> np.ndarray:
    pool = np.zeros((12, 42), dtype=np.float32)
    for offset, part in ((0, 0), (21, 6)):
        pool[part, offset] = 1
        for finger in range(5):
            pool[part + finger + 1, offset + 1 + finger * 4:offset + 5 + finger * 4] = .25
    return pool


class DistanceGCN(tf.keras.layers.Layer):
    def __init__(self, channels: int, adjacencies: list[np.ndarray]):
        super().__init__()
        self.adjacencies = [tf.constant(a) for a in adjacencies]
        self.projections = [tf.keras.layers.Dense(channels) for _ in adjacencies]
        self.bn = tf.keras.layers.BatchNormalization()

    def call(self, x, training=False):
        output = tf.add_n([tf.matmul(a, projection(x))
                           for a, projection in zip(self.adjacencies, self.projections)])
        return tf.nn.relu(self.bn(output, training=training))


class HandGCN(tf.keras.Model):
    """VOYA's 2 fine GCN + 1 part GCN + temporal attention architecture."""

    def __init__(self, input_dim: int, classes: int):
        super().__init__(name="voya_handgcn_tf")
        self.input_dim = input_dim
        self.input_projection = tf.keras.layers.Dense(64)
        self.fine = [DistanceGCN(64, _hand_adjacencies(42)) for _ in range(2)]
        self.pool = tf.constant(_pooling())
        self.part = DistanceGCN(64, _hand_adjacencies(12))
        self.temporal1 = tf.keras.layers.Conv1D(128, 3, padding="same", activation="relu")
        self.temporal2 = tf.keras.layers.Conv1D(128, 3, padding="same", activation="relu")
        self.attention1 = tf.keras.layers.Dense(64, activation="relu")
        self.attention2 = tf.keras.layers.Dense(1)
        self.head1 = tf.keras.layers.Dense(64, activation="relu")
        self.dropout = tf.keras.layers.Dropout(.3)
        self.head2 = tf.keras.layers.Dense(classes)

    def call(self, inputs, training=False):
        shape = tf.shape(inputs)
        x = tf.reshape(inputs, [shape[0], shape[1], 42, self.input_dim // 42])
        x = self.input_projection(x)
        for layer in self.fine:
            x = layer(x, training=training)
        x = tf.matmul(self.pool, x)
        x = self.part(x, training=training)
        x = tf.reduce_mean(x, axis=2)
        x = self.temporal2(self.temporal1(x))
        weights = tf.nn.softmax(self.attention2(self.attention1(x)), axis=1)
        x = tf.reduce_sum(x * weights, axis=1)
        return self.head2(self.dropout(self.head1(x), training=training))


class EdgeFeatureConv(tf.keras.layers.Layer):
    """Feature-space kNN edge branch used by the 42-joint HD adaptation."""

    def __init__(self, channels: int, neighbors: int):
        super().__init__()
        self.neighbors = neighbors
        self.project = tf.keras.layers.Dense(channels)
        self.bn = tf.keras.layers.BatchNormalization()

    def call(self, x, training=False):
        pooled = tf.reduce_mean(x, axis=1)  # [B,V,C]
        square = tf.reduce_sum(tf.square(pooled), axis=-1, keepdims=True)
        distances = square + tf.transpose(square, [0, 2, 1]) - 2 * tf.matmul(pooled, pooled, transpose_b=True)
        indices = tf.math.top_k(-distances, k=self.neighbors).indices
        neighbors = tf.gather(pooled, indices, axis=1, batch_dims=1)
        centers = tf.broadcast_to(pooled[:, :, None, :], tf.shape(neighbors))
        edges = tf.concat([neighbors - centers, centers], axis=-1)
        projected = self.project(edges)
        projected = tf.nn.leaky_relu(self.bn(projected, training=training), alpha=.2)
        return tf.reduce_max(projected, axis=2)[:, None, :, :]


class HDGraphUnit(tf.keras.layers.Layer):
    def __init__(self, in_channels: int, out_channels: int, graph: np.ndarray, attention: bool):
        super().__init__()
        self.graph_init = graph
        self.levels = graph.shape[0]
        reduced = out_channels // 4
        self.down = [tf.keras.layers.Conv2D(reduced, 1) for _ in range(self.levels)]
        self.down_bn = [tf.keras.layers.BatchNormalization() for _ in range(self.levels)]
        self.branches = [[tf.keras.layers.Conv2D(reduced, 1) for _ in range(3)]
                         for _ in range(self.levels)]
        self.branch_bn = [[tf.keras.layers.BatchNormalization() for _ in range(3)]
                          for _ in range(self.levels)]
        self.edges = [EdgeFeatureConv(reduced, 5) for _ in range(self.levels)]
        self.attention = attention
        if attention:
            self.attention1 = tf.keras.layers.Dense(max(4, out_channels // 4), activation="relu")
            self.attention2 = tf.keras.layers.Dense(1, activation="sigmoid")
        self.bn = tf.keras.layers.BatchNormalization()
        self.skip = tf.keras.layers.Conv2D(out_channels, 1) if in_channels != out_channels else None
        self.skip_bn = tf.keras.layers.BatchNormalization() if self.skip else None

    def build(self, input_shape):
        self.topology = self.add_weight(name="topology", shape=self.graph_init.shape,
                                        initializer=tf.keras.initializers.Constant(self.graph_init), trainable=True)
        super().build(input_shape)

    def call(self, x, training=False):
        outputs = []
        for level in range(self.levels):
            reduced = tf.nn.relu(self.down_bn[level](self.down[level](x), training=training))
            parts = []
            for subset in range(3):
                moved = tf.matmul(self.topology[level, subset], reduced)
                parts.append(self.branch_bn[level][subset](self.branches[level][subset](moved), training=training))
            edge = self.edges[level](reduced, training=training)
            parts.append(tf.broadcast_to(edge, tf.concat([tf.shape(reduced)[:2], tf.shape(edge)[2:3],
                                                          tf.shape(edge)[3:4]], axis=0)))
            outputs.append(tf.concat(parts, axis=-1))
        if self.attention:
            pooled = tf.stack([tf.reduce_mean(item, axis=[1, 2]) for item in outputs], axis=1)
            weights = self.attention2(self.attention1(pooled))[:, :, None, None, :]
            merged = tf.reduce_sum(tf.stack(outputs, axis=1) * weights, axis=1)
        else:
            merged = tf.add_n(outputs)
        residual = x if self.skip is None else self.skip_bn(self.skip(x), training=training)
        return tf.nn.relu(self.bn(merged, training=training) + residual)


class CTRSubset(tf.keras.layers.Layer):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        relation = max(8, in_channels // 8)
        self.query = tf.keras.layers.Conv2D(relation, 1)
        self.key = tf.keras.layers.Conv2D(relation, 1)
        self.value = tf.keras.layers.Conv2D(out_channels, 1)
        self.refine = tf.keras.layers.Dense(out_channels)

    def call(self, x, adjacency, alpha):
        query = tf.reduce_mean(self.query(x), axis=1)
        key = tf.reduce_mean(self.key(x), axis=1)
        relation = tf.nn.tanh(query[:, :, None, :] - key[:, None, :, :])
        topology = adjacency[None, None, :, :] + alpha * tf.transpose(self.refine(relation), [0, 3, 1, 2])
        value = tf.transpose(self.value(x), [0, 3, 2, 1])
        return tf.transpose(tf.matmul(topology, value), [0, 3, 2, 1])


class CTRGraphUnit(tf.keras.layers.Layer):
    def __init__(self, in_channels: int, out_channels: int, adjacency: np.ndarray):
        super().__init__()
        self.adjacency_init = adjacency
        self.subsets = [CTRSubset(in_channels, out_channels) for _ in range(3)]
        self.bn = tf.keras.layers.BatchNormalization()
        self.skip = tf.keras.layers.Conv2D(out_channels, 1) if in_channels != out_channels else None
        self.skip_bn = tf.keras.layers.BatchNormalization() if self.skip else None

    def build(self, input_shape):
        self.topology = self.add_weight(name="topology", shape=self.adjacency_init.shape,
                                        initializer=tf.keras.initializers.Constant(self.adjacency_init), trainable=True)
        self.alpha = self.add_weight(name="alpha", shape=(), initializer="zeros", trainable=True)
        super().build(input_shape)

    def call(self, x, training=False):
        merged = tf.add_n([subset(x, self.topology[i], self.alpha)
                           for i, subset in enumerate(self.subsets)])
        residual = x if self.skip is None else self.skip_bn(self.skip(x), training=training)
        return tf.nn.relu(self.bn(merged, training=training) + residual)


class TemporalBranches(tf.keras.layers.Layer):
    def __init__(self, channels: int, stride: int):
        super().__init__()
        self.stride = stride
        branch_channels = channels // 4
        self.projections = [tf.keras.layers.Conv2D(branch_channels, 1) for _ in range(3)]
        self.projection_bn = [tf.keras.layers.BatchNormalization() for _ in range(3)]
        self.dilated = [tf.keras.layers.Conv2D(branch_channels, (5, 1),
                                               dilation_rate=(d, 1), padding="same") for d in (1, 2)]
        self.dilated_bn = [tf.keras.layers.BatchNormalization() for _ in range(2)]
        self.pool = tf.keras.layers.MaxPool2D((3, 1), strides=(stride, 1), padding="same")
        self.pool_bn = tf.keras.layers.BatchNormalization()
        self.point = tf.keras.layers.Conv2D(branch_channels, 1, strides=(stride, 1))
        self.point_bn = tf.keras.layers.BatchNormalization()

    def call(self, x, training=False):
        projected = [tf.nn.relu(bn(conv(x), training=training))
                     for conv, bn in zip(self.projections, self.projection_bn)]
        parts = [bn(conv(projected[i])[:, ::self.stride, :, :], training=training)
                 for i, (conv, bn) in enumerate(zip(self.dilated, self.dilated_bn))]
        parts.append(self.pool_bn(self.pool(projected[2]), training=training))
        parts.append(self.point_bn(self.point(x), training=training))
        return tf.concat(parts, axis=-1)


class SpatialTemporal(tf.keras.layers.Layer):
    def __init__(self, graph, in_channels: int, out_channels: int, stride: int, residual: bool):
        super().__init__()
        self.graph = graph
        self.temporal = TemporalBranches(out_channels, stride)
        self.skip = (None if not residual else
                     tf.keras.layers.Conv2D(out_channels, 1, strides=(stride, 1))
                     if in_channels != out_channels or stride != 1 else "identity")
        self.skip_bn = tf.keras.layers.BatchNormalization() if self.skip not in (None, "identity") else None

    def call(self, x, training=False):
        output = self.temporal(self.graph(x, training=training), training=training)
        if self.skip == "identity":
            output += x
        elif self.skip is not None:
            output += self.skip_bn(self.skip(x), training=training)
        return tf.nn.relu(output)


class PaperGCN(tf.keras.Model):
    """Ten-stage HD-GCN or CTR-GCN adaptation with TFLite-compatible ops."""

    def __init__(self, family: str, input_dim: int, classes: int, base_width: int):
        super().__init__(name=f"{family}_tf")
        self.input_dim = input_dim
        self.data_bn = tf.keras.layers.BatchNormalization()
        self.units = []
        if family == "hd_gcn":
            graph = hierarchical_hand_graph()[0].numpy()
        elif family == "ctr_gcn":
            graph = directed_hand_graph().numpy()
        else:
            raise ValueError(f"Unknown family: {family}")
        in_channels = input_dim // 42
        schedule = ((base_width, 1),) * 4 + ((base_width * 2, 2),) + ((base_width * 2, 1),) * 2 + ((base_width * 4, 2),) + ((base_width * 4, 1),) * 2
        for index, (out_channels, stride) in enumerate(schedule):
            unit = (HDGraphUnit(in_channels, out_channels, graph, attention=index != 0)
                    if family == "hd_gcn" else CTRGraphUnit(in_channels, out_channels, graph))
            self.units.append(SpatialTemporal(unit, in_channels, out_channels, stride, residual=index != 0))
            in_channels = out_channels
        self.dropout = tf.keras.layers.Dropout(.3)
        self.classifier = tf.keras.layers.Dense(classes)

    def call(self, inputs, training=False):
        shape = tf.shape(inputs)
        x = self.data_bn(inputs, training=training)
        x = tf.reshape(x, [shape[0], shape[1], 42, self.input_dim // 42])
        for unit in self.units:
            x = unit(x, training=training)
        return self.classifier(self.dropout(tf.reduce_mean(x, axis=[1, 2]), training=training))


def build_tf_model(name: str, input_dim: int, classes: int, base_width: int = 16) -> tf.keras.Model:
    if input_dim not in (84, 126):
        raise ValueError("Expected 42 hand joints with xy or xyz coordinates")
    if name == "voya_handgcn":
        return HandGCN(input_dim, classes)
    if name in ("hd_gcn", "ctr_gcn"):
        if base_width < 16 or base_width % 4:
            raise ValueError("base_width must be >=16 and divisible by four")
        return PaperGCN(name, input_dim, classes, base_width)
    raise ValueError(f"Unknown model: {name}")
