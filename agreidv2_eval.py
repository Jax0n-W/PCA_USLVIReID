# -*- coding: utf-8 -*-
"""AG-ReID.v2 evaluation shared by the PGM / BMIL / PCAL baselines.

The logic is copied from Jax0n-W/PCLHD (examples/PCLHD_AGReIDv2_test.py and
examples/PCLHD_AGReID_g2ag.py) so that the baselines are scored with exactly
the same protocol as the PCLHD AG-ReID.v2 baseline:

* ground cameras C2 (wearable) / C3 (CCTV) -> visible branch, modal=1
* aerial camera  C0                        -> infrared branch, modal=2
* features = mean of image and horizontal flip, L2-normalised
* similarity = inner product, eval_agreid (same-pid same-cam removal)

All four official protocols: exp1 A->C, exp2 A->W, exp4 C->A, exp5 W->A.
During training only exp4 (C->A) is used to select model_best by Rank-1.
"""
from __future__ import absolute_import, print_function

import csv
import os
import os.path as osp
import time

import numpy as np
import torch
import torch.utils.data as data
from PIL import Image

from agreid_identity import (
    DATASET_SPECS, parse_agreidv2_manifest, validate_agreidv2_protocol)
from clustercontrast.utils.data import transforms as T


ALL_PROTOCOLS = ("exp1", "exp2", "exp4", "exp5")
SELECTION_PROTOCOL = "exp4"

# protocol -> (query cameras, gallery cameras)
PROTOCOL_CAMERAS = {
    "exp1": ({0}, {3}),
    "exp2": ({0}, {2}),
    "exp4": ({3}, {0}),
    "exp5": ({2}, {0}),
}

try:
    _LANCZOS = Image.LANCZOS
except AttributeError:  # Pillow >= 10
    _LANCZOS = Image.Resampling.LANCZOS


def modal_for_camid(camid):
    """Map AG-ReID.v2 camera C to the two-branch model modal."""
    camid = int(camid)
    if camid == 0:
        return 2
    if camid in (2, 3):
        return 1
    raise ValueError("Unsupported AG-ReID.v2 camera C{}".format(camid))


class LazyTestData(data.Dataset):
    """Path-backed test set; does not preload all images into memory."""

    def __init__(self, paths, labels, transform, img_size=(144, 288)):
        self.paths = list(paths)
        self.labels = labels
        self.transform = transform
        self.img_size = img_size

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as img:
            img = img.convert("RGB").resize(
                (self.img_size[0], self.img_size[1]), _LANCZOS)
            image = np.array(img)
        return self.transform(image), self.labels[index]

    def __len__(self):
        return len(self.paths)


def build_test_transform(height=288, width=144):
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])
    return T.Compose([
        T.ToPILImage(), T.Resize((height, width)), T.ToTensor(), normalize])


def fliplr(img):
    inv_idx = torch.arange(img.size(3) - 1, -1, -1).long()
    return img.index_select(3, inv_idx)


def extract_feat_modal(model, loader, n, modal, pool_dim=2048):
    """Same feature as PCLHD: (f(x) + f(flip(x))) / 2, then L2 norm."""
    model.eval()
    feats = np.zeros((n, pool_dim), dtype=np.float32)
    ptr = 0
    start = time.time()
    with torch.no_grad():
        for inputs, _ in loader:
            batch_num = inputs.size(0)
            flip_inputs = fliplr(inputs)
            inputs = inputs.cuda()
            flip_inputs = flip_inputs.cuda()
            f1 = model(inputs, inputs, modal)
            f2 = model(flip_inputs, flip_inputs, modal)
            f = (f1.detach() + f2.detach()) / 2
            f = f.div(torch.norm(f, p=2, dim=1, keepdim=True).expand_as(f))
            feats[ptr:ptr + batch_num, :] = f.cpu().numpy()
            ptr += batch_num
    assert ptr == n, "extracted {} features, expected {}".format(ptr, n)
    print("Extracting modal={} features: {} images, {:.1f}s".format(
        modal, n, time.time() - start))
    return feats


def eval_agreid(distmat, q_pids, g_pids, max_rank=20, q_camids=None,
                g_camids=None):
    """Copied unchanged from PCLHD examples/PCLHD_AGReID_g2ag.py."""
    num_q, num_g = distmat.shape
    if num_g < max_rank:
        max_rank = num_g
        print("Note: number of gallery samples is quite small, got {}".format(
            num_g))
    indices = np.argsort(distmat, axis=1)
    matches = (g_pids[indices] == q_pids[:, np.newaxis]).astype(np.int32)

    all_cmc = []
    all_AP = []
    all_INP = []
    num_valid_q = 0.

    if q_camids is None:
        q_camids = np.ones(num_q).astype(np.int32)
    if g_camids is None:
        g_camids = 2 * np.ones(num_g).astype(np.int32)

    for q_idx in range(num_q):
        q_pid = q_pids[q_idx]
        q_camid = q_camids[q_idx]
        order = indices[q_idx]
        remove = (g_pids[order] == q_pid) & (g_camids[order] == q_camid)
        keep = np.invert(remove)
        raw_cmc = matches[q_idx][keep]
        if not np.any(raw_cmc):
            continue
        cmc = raw_cmc.cumsum()
        pos_idx = np.where(raw_cmc == 1)
        pos_max_idx = np.max(pos_idx)
        inp = cmc[pos_max_idx] / (pos_max_idx + 1.0)
        all_INP.append(inp)
        cmc[cmc > 1] = 1
        all_cmc.append(cmc[:max_rank])
        num_valid_q += 1.
        num_rel = raw_cmc.sum()
        tmp_cmc = raw_cmc.cumsum()
        tmp_cmc = [x / (i + 1.) for i, x in enumerate(tmp_cmc)]
        tmp_cmc = np.asarray(tmp_cmc) * raw_cmc
        AP = tmp_cmc.sum() / num_rel
        all_AP.append(AP)

    assert num_valid_q > 0, \
        "Error: all query identities do not appear in gallery"

    all_cmc = np.asarray(all_cmc).astype(np.float32)
    all_cmc = all_cmc.sum(0) / num_valid_q
    mAP = np.mean(all_AP)
    mINP = np.mean(all_INP)
    return all_cmc, mAP, mINP


def _extract_entries(model, entries, transform, height, width, batch_size,
                     workers):
    """Extract in manifest order, routing each image by its camera C."""
    features = np.zeros((len(entries), 2048), dtype=np.float32)
    for modal in (1, 2):
        indexes = [i for i, e in enumerate(entries)
                   if modal_for_camid(e.camid) == modal]
        if not indexes:
            continue
        paths = [entries[i].path for i in indexes]
        labels = np.zeros(len(paths), dtype=np.int64)
        loader = data.DataLoader(
            LazyTestData(paths, labels, transform, img_size=(width, height)),
            batch_size=batch_size, shuffle=False, num_workers=workers)
        modal_feats = extract_feat_modal(model, loader, len(paths), modal)
        for local_i, entry_i in enumerate(indexes):
            features[entry_i] = modal_feats[local_i]
    return features


def evaluate_protocol(model, data_dir, protocol_key, height=288, width=144,
                      batch_size=64, workers=4):
    spec = DATASET_SPECS["agreidv2"]["protocols"][protocol_key]
    query, gallery = parse_agreidv2_manifest(
        data_dir, protocol_key, validate=True)
    counts = validate_agreidv2_protocol(protocol_key, query, gallery)
    exp_q, exp_g = PROTOCOL_CAMERAS[protocol_key]
    act_q = {e.camid for e in query}
    act_g = {e.camid for e in gallery}
    if act_q != exp_q or act_g != exp_g:
        raise RuntimeError(
            "AG-ReID.v2 {} camera mismatch: expected {}/{}, got {}/{}".format(
                protocol_key, sorted(exp_q), sorted(exp_g),
                sorted(act_q), sorted(act_g)))

    transform = build_test_transform(height, width)
    qf = _extract_entries(model, query, transform, height, width,
                          batch_size, workers)
    gf = _extract_entries(model, gallery, transform, height, width,
                          batch_size, workers)
    sim = np.matmul(qf, gf.T)
    cmc, mAP, mINP = eval_agreid(
        -sim,
        np.asarray([e.pid for e in query]),
        np.asarray([e.pid for e in gallery]),
        q_camids=np.asarray([e.camid for e in query]),
        g_camids=np.asarray([e.camid for e in gallery]))
    print("{} {}: Rank-1={:.2%} Rank-5={:.2%} Rank-10={:.2%} "
          "mAP={:.2%} mINP={:.2%}".format(
              protocol_key, spec["name"], cmc[0], cmc[4], cmc[9], mAP, mINP))
    return {
        "protocol": protocol_key,
        "direction": spec["name"],
        "query_images": len(query),
        "gallery_images": len(gallery),
        "identities": counts["union_identities"],
        "rank1": float(cmc[0]),
        "rank5": float(cmc[4]),
        "rank10": float(cmc[9]),
        "mAP": float(mAP),
        "mINP": float(mINP),
    }


def evaluate_agreidv2(model, data_dir, protocols=ALL_PROTOCOLS, height=288,
                      width=144, batch_size=64, workers=4):
    """Evaluate the given protocols; returns {protocol_key: result_dict}."""
    results = {}
    for key in protocols:
        results[key] = evaluate_protocol(
            model, data_dir, key, height=height, width=width,
            batch_size=batch_size, workers=workers)
    return results


def write_results_csv(results, path, extra=None):
    """Write one row per protocol; ``extra`` columns are repeated per row."""
    extra = dict(extra or {})
    rows = []
    for key in ALL_PROTOCOLS:
        if key in results:
            row = dict(results[key])
            row.update(extra)
            rows.append(row)
    if not rows:
        return None
    path = osp.abspath(osp.expanduser(path))
    if osp.dirname(path):
        os.makedirs(osp.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("AG-ReID.v2 results CSV: {}".format(path))
    return path
