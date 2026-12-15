# -*- coding: utf-8 -*-
"""Decide visible/infrared branch membership from an image path.

The original USL-VI-ReID code tests ``'rgb_modify' in fname`` /
``'ir_modify' in fname``. AG-ReID.v2 train_all paths contain neither, so
those checks silently fail (empty lists, NaN Jaccard rows, or
AssertionError). These helpers keep the SYSU/RegDB behaviour and add the
AG-ReID.v2 rule: aerial C0 -> infrared branch, ground C2/C3 -> visible
branch (the same mapping as the PCLHD AG-ReID.v2 baseline).
"""
from __future__ import absolute_import

import os.path as osp

try:
    from functools import lru_cache
except ImportError:  # Python 2 fallback, not expected in practice
    def lru_cache(maxsize=None):
        def wrap(func):
            return func
        return wrap

from agreid_identity import parse_agreid_name


AERIAL_CAMERAS = frozenset([0])
GROUND_CAMERAS = frozenset([2, 3])


@lru_cache(maxsize=None)
def path_modality(fname):
    """Return 'ir' (aerial / infrared branch) or 'rgb' (ground / visible)."""
    fname = str(fname)
    parts = set(fname.replace('\\', '/').split('/'))
    if {'aerial_modify', 'ground_modify'} <= parts:
        raise ValueError('Ambiguous LAGPeR path: ' + fname)
    if 'aerial_modify' in parts:
        return 'ir'
    if 'ground_modify' in parts:
        return 'rgb'
    if 'ir_modify' in fname:
        return 'ir'
    if 'rgb_modify' in fname:
        return 'rgb'
    camid = parse_agreid_name(osp.basename(fname)).camid
    if camid in AERIAL_CAMERAS:
        return 'ir'
    if camid in GROUND_CAMERAS:
        return 'rgb'
    raise ValueError(
        "Cannot map image to a branch (camera C{}): {}".format(camid, fname))


def is_ir_path(fname):
    return path_modality(fname) == 'ir'


def is_rgb_path(fname):
    return path_modality(fname) == 'rgb'
