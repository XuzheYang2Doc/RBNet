"""Summarize feature responses and draw them on a caller-provided axis."""

import numpy as np


def feature_response(features):
    """Mean absolute activation across channels, scaled to the unit interval."""
    array = np.asarray(features, dtype=float)
    if array.ndim != 3 or not array.size or not np.isfinite(array).all():
        raise ValueError("Expected finite values arranged by channel, row and column")
    magnitude = np.abs(array)
    peak = magnitude.max()
    if peak:
        magnitude /= peak
    response = magnitude.mean(axis=0)
    response -= response.min()
    span = response.max()
    if span:
        response /= span
    return response


def plot_response(features, axis):
    """Display relative activation without reading or writing any files."""
    artist = axis.imshow(feature_response(features), cmap="magma",
                         interpolation="nearest", vmin=0, vmax=1)
    axis.set_title("Relative feature response")
    axis.set_axis_off()
    return artist
