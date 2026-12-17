"""Descriptive checks for the fixed test split, before map quantisation."""
import numpy as np


def cover_inside(wc, outlines):
    codes, counts = np.unique(wc[outlines], return_counts=True)
    return {"cells": int(counts.sum()),
            "by_worldcover_code": dict(zip(map(str, codes), map(int, counts)))}


def held_out(pred, reference, uncertainty, cover):
    """An absent outline means no match, not proof of a mistake."""
    inside = pred & reference
    outside = pred & ~reference
    return {
        "cells": int(pred.size),
        "predicted_inside": int(inside.sum()),
        "predicted_outside": int(outside.sum()),
        "missed_inside": int((~pred & reference).sum()),
        "other_outside": int((~pred & ~reference).sum()),
        "outside_with_tree_cover": int((outside & (cover == 10)).sum()),
        "outside_above_half_entropy": int((outside & (uncertainty > .5)).sum()),
        "inside_above_half_entropy": int((inside & (uncertainty > .5)).sum()),
    }


def base_agreement(pred, labels, garden):
    mask = (labels >= 0) & (labels < garden)
    if not mask.any():
        raise ValueError("No known base labels in evaluation")
    return float((pred[mask] == labels[mask]).mean())
