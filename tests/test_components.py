"""Component counts: detection at >= 50 % coverage, class by mode, border vs interior, false components."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from dmgcd.components import component_columns, component_metrics, counts_to_row, sum_component_columns, tile_components


def test_detection_class_mode_and_location() -> None:
    gt = np.zeros((20, 20), np.int64)
    pred = np.zeros_like(gt)
    gt[0:4, 0:4] = 2              # border component, damaged
    pred[0:4, 0:2] = 2            # 8 / 16 px covered = 50 % -> detected as damaged
    gt[8:12, 8:12] = 3            # interior, destroyed
    pred[8:12, 8:9] = 3           # 4 / 16 = 25 % -> missed
    gt[14:17, 14:17] = 1          # interior intact, predicted mostly destroyed
    pred[14:17, 14:17] = 3
    pred[14, 14] = 1
    c = tile_components(gt, pred)
    assert c.n_gt == 3 and c.median_area == 16.0
    assert c.conf[0, 1, 2] == 1                       # border: damaged -> damaged
    assert c.conf[1, 2, 0] == 1                       # interior: destroyed missed
    assert c.conf[1, 0, 3] == 1                       # interior: intact -> destroyed (mode)
    assert c.false.sum() == 0


def test_merged_neighbours_mode_ignore_and_false_components() -> None:
    gt = np.zeros((16, 16), np.int64)
    gt[4:8, 4:8] = 1
    gt[4:8, 8:10] = 2             # touches -> one component, mode intact (16 vs 8)
    gt[12:14, 2:4] = 255          # ignore region, never a component
    pred = np.zeros_like(gt)
    pred[4:8, 4:10] = 1
    pred[12:14, 2:4] = 2          # only over ignore pixels -> not a false component
    pred[1:3, 12:14] = 3          # interior false destroyed
    pred[15, 0] = 2               # border false damaged
    c = tile_components(gt, pred)
    assert c.n_gt == 1 and c.conf.sum() == 1 and c.conf[1, 0, 1] == 1
    assert c.false[1, 2] == 1 and c.false[0, 1] == 1 and c.false.sum() == 2


def test_rows_sum_and_metrics() -> None:
    gt = np.zeros((10, 10), np.int64)
    gt[2:5, 2:5] = 2
    pred = gt.copy()
    pred[7:9, 7:9] = 2
    row = counts_to_row(tile_components(gt, pred))
    assert list(row) == component_columns()
    df = pd.DataFrame([row, row])
    conf, false = sum_component_columns(df)
    assert conf[1, 2] == 2 and false[1] == 2
    m = component_metrics(conf, false)
    assert m["component_R_damaged"] == 1.0 and m["component_P_damaged"] == 0.5
    assert m["component_R_building"] == 1.0 and math.isnan(m["component_F1_intact"])
    empty = tile_components(np.zeros((5, 5), np.int64), np.zeros((5, 5), np.int64))
    assert empty.n_gt == 0 and math.isnan(empty.median_area) and empty.conf.sum() == 0
