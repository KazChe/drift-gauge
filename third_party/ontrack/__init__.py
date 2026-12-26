"""Vendored OnTrack (cribl-ai/ONTRACK, Apache 2.0). See NOTICE for provenance.

The algorithm lives in ontrack.py, which is kept byte-identical to upstream.
This file only re-exports the public API.
"""

from .ontrack import Config, Event, OnTrack, Reference, cos_dist, hop_distance_matrix

__all__ = [
    "Config",
    "Event",
    "OnTrack",
    "Reference",
    "cos_dist",
    "hop_distance_matrix",
]
