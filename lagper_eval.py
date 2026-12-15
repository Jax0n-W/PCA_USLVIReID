"""SeCap evaluation from Jax0n-W/PCLHD examples/PCLHD_LAGPeR_g2ag.py."""
import csv
import os
import os.path as osp
import re
import time
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from torch.autograd import Variable
import torch.utils.data as data

from clustercontrast.utils.data import transforms as T

ALL_PROTOCOLS = ('A2G', 'G2A', 'G2A+G')
SELECTION_PROTOCOL = 'G2A'
PROTOCOL_FILES = dict(zip(ALL_PROTOCOLS, (
    'exp3_A2G+.txt', 'exp4_G2A+.txt', 'exp5_G2A+G.txt')))


class TestData(data.Dataset):
    """Dataset that loads images on demand from path list (lazy loading)."""
    def __init__(self, test_img_file, test_label, transform=None, img_size=(144, 288)):
        self.test_img_file = test_img_file
        self.test_label = test_label
        self.transform = transform
        self.img_size = img_size

    def __getitem__(self, index):
        img_path = self.test_img_file[index]
        target = self.test_label[index]
        img = Image.open(img_path)
        img = img.resize((self.img_size[0], self.img_size[1]), Image.LANCZOS)
        img_array = np.array(img)
        img_tensor = self.transform(img_array)
        return img_tensor, target

    def __len__(self):
        return len(self.test_img_file)


def fliplr(img):
    """Horizontal flip."""
    inv_idx = torch.arange(img.size(3) - 1, -1, -1).long()
    img_flip = img.index_select(3, inv_idx)
    return img_flip


def extract_feat_modal(model, loader, n, modal=1):
    """
    Extract features with specified modal.

    Args:
        model: PCLHD agw model
        loader: DataLoader
        n: number of samples
        modal: 1 = RGB (Ground), 2 = IR (Aerial)
    """
    pool_dim = 2048
    net = model
    net.eval()
    modal_name = 'RGB(Ground)' if modal == 1 else 'IR(Aerial)'
    print('Extracting features (modal={}: {})...'.format(modal, modal_name))
    start = time.time()
    ptr = 0
    feat_fc = np.zeros((n, pool_dim))
    with torch.no_grad():
        for batch_idx, (input, label) in enumerate(loader):
            batch_num = input.size(0)
            flip_input = fliplr(input)
            input = Variable(input.cuda())
            feat_fc_out = net(input, input, modal)
            flip_input = Variable(flip_input.cuda())
            feat_fc_1 = net(flip_input, flip_input, modal)
            feature_fc = (feat_fc_out.detach() + feat_fc_1.detach()) / 2
            fnorm_fc = torch.norm(feature_fc, p=2, dim=1, keepdim=True)
            feature_fc = feature_fc.div(fnorm_fc.expand_as(feature_fc))
            feat_fc[ptr:ptr + batch_num, :] = feature_fc.cpu().numpy()
            ptr = ptr + batch_num
    print('Extracting Time: {:.3f}'.format(time.time() - start))
    return feat_fc


def parse_lagper_pid_and_camid(fname):
    """
    Extract PID and camera ID from LAGPeR filename.

    SeCap uses pattern: `r'([-\\d]+)_c([-\\d]+)'` and matches formats like:
      - "P0001_c1.jpg"       -> pid=1, camid=1
      - "2332_c19_000009.jpg" -> pid=2332, camid=19
      - "-1_c1_000004.jpg"   -> pid=-1, camid=1 (distractor/junk, kept as noise)

    Returns:
        (pid, camid) as ints, or (None, None) if parse fails
    """
    # SeCap-style pattern: match any sequence of digits (including leading '-') after "P" or at start
    pattern = re.compile(r'([-\d]+)_c([-\d]+)')
    m = pattern.search(fname)
    if m is not None:
        pid = int(m.group(1))
        camid = int(m.group(2))
        return pid, camid
    return None, None


def map_camid(camid):
    """
    Map camera ID according to SeCap LAGPeR convention.

    SeCap convention:
      - camid in [3, 6, 9, 13, 16, 19, 22] -> 'Aerial' (IR)
      - otherwise -> 'Ground' (RGB)
      - If camid > 10: camid -= 1

    Returns:
        (mapped_camid, is_aerial)
    """
    if camid in [3, 6, 9, 13, 16, 19, 22]:
        is_aerial = True
    else:
        is_aerial = False
    if camid > 10:
        camid -= 1
    return camid, is_aerial


def is_aerial_from_folder(folder_name):
    """
    Determine if a folder contains aerial (IR) or ground (RGB) images.

    Folder naming:
      - 'aerial' in folder name -> aerial/IR (modal=2)
      - 'ground' in folder name -> ground/RGB (modal=1)

    Returns:
        True if aerial/IR, False if ground/RGB
    """
    folder_lower = folder_name.lower()
    if 'aerial' in folder_lower:
        return True
    elif 'ground' in folder_lower:
        return False
    else:
        # Default: if folder is named 'query' or 'gallery' without aerial/ground,
        # we need to be more careful. Check for 'ir' in folder name.
        if 'ir' in folder_lower or 'thermal' in folder_lower:
            return True
        return False


def parse_secap_protocol_entry(rel_path, data_dir):
    """
    Parse a single line from a SeCap protocol .txt file.

    The line is a relative path like:
      query_aerial/P0001_c1.jpg
      bounding_box_test_ground/P0007_c3.jpg

    SeCap LAGPeR behavior:
      - PID=-1 (distractor/junk) images are KEPT as gallery noise
      - Follows original SeCap logic: if pid == -1: do NOT skip

    Returns:
        (abs_path, pid, camid, is_aerial, is_junk) or None if parsing/timeout
    """
    rel_path = rel_path.strip().replace('\\', '/')
    abs_path = osp.join(data_dir, rel_path)

    if not osp.exists(abs_path):
        # File not found - try without the leading newline
        print("  ⚠ File not found: {}".format(abs_path))
        return None

    folder_name = osp.basename(osp.dirname(rel_path))
    fname = osp.basename(abs_path)

    pid, camid = parse_lagper_pid_and_camid(fname)
    if pid is None:
        print("  ⚠ Cannot parse PID/camid from filename: {}  [skipping]".format(fname))
        return None

    # Map camid according to SeCap convention
    mapped_camid, is_aerial = map_camid(camid)
    is_junk = (pid == -1)

    return (abs_path, pid, mapped_camid, is_aerial, is_junk)


def parse_secap_protocol_txt(txt_path, data_dir):
    """
    Read SeCap protocol .txt file, parse query and gallery entries.

    The file contains relative paths, one per line.
    Query entries are those with 'query' in the folder path.
    Gallery entries are those with 'gallery' or 'bounding_box_test' in the folder path.

    Returns:
        query_list: list of (abs_path, pid, camid, is_aerial)
        gallery_list: list of (abs_path, pid, camid, is_aerial)
    """
    if not osp.exists(txt_path):
        print("  ⚠ Protocol file not found: {}".format(txt_path))
        return [], []

    query_list = []
    gallery_list = []

    with open(txt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            entry = parse_secap_protocol_entry(line, data_dir)
            if entry is None:
                continue

            # entry format: (abs_path, pid, mapped_camid, is_aerial, is_junk)
            #   - is_junk (pid==-1) images are KEPT as noise in gallery
            abs_path, pid, camid, is_aerial, is_junk = entry
            rel_path = line.replace('\\', '/')

            # Protocol file format: <top_folder>/<pid_subfolder>/<filename>.jpg
            #   e.g.  query_aerial/2332/2332_c19_000009.jpg
            #         bounding_box_test_ground/2332/2332_c19_000003.jpg
            #   The top-level folder determines query vs gallery.
            top_folder = rel_path.split('/')[0]

            # Determine if query or gallery from top-level folder name
            # SeCap convention: 'query_*' folders are query,
            #   'bounding_box_test_*', 'bounding_box_gallery', 'gallery_*' are gallery
            if top_folder.startswith('query_'):
                query_list.append((abs_path, pid, camid, is_aerial))
            elif (top_folder.startswith('bounding_box_test_')
                  or top_folder.startswith('bounding_box_gallery')
                  or top_folder.startswith('gallery_')):
                gallery_list.append((abs_path, pid, camid, is_aerial))
            else:
                # Fallback: check if the folder name contains 'query'
                if 'query' in top_folder.lower():
                    query_list.append((abs_path, pid, camid, is_aerial))
                else:
                    gallery_list.append((abs_path, pid, camid, is_aerial))

    return query_list, gallery_list


def eval_lagper(distmat, q_pids, g_pids, max_rank=20, q_camids=None, g_camids=None):
    """
    Standard ReID evaluation (same as test_LAG.py's eval_lagper).

    Args:
        distmat: distance matrix (negative cosine similarity, so smaller = more similar)
        q_pids: query person IDs
        g_pids: gallery person IDs
        max_rank: maximum rank for CMC
        q_camids: query camera IDs (used to filter same-camera same-ID)
        g_camids: gallery camera IDs
    """
    num_q, num_g = distmat.shape
    if num_g < max_rank:
        max_rank = num_g
        print("Note: number of gallery samples is quite small, got {}".format(num_g))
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

    assert num_valid_q > 0, "Error: all query identities do not appear in gallery"

    all_cmc = np.asarray(all_cmc).astype(np.float32)
    all_cmc = all_cmc.sum(0) / num_valid_q
    mAP = np.mean(all_AP)
    mINP = np.mean(all_INP)
    return all_cmc, mAP, mINP


def evaluate_mode(model, query_entries, gall_entries, transform_test, args, mode_name, img_size=(144, 288)):
    """
    Evaluate a single mode (A2G, G2A, or G2A+G).

    Args:
        model: PCLHD agw model
        query_entries: list of (abs_path, pid, camid, is_aerial)
        gall_entries: list of (abs_path, pid, camid, is_aerial)
        transform_test: image transform
        args: command line args
        mode_name: e.g. "A2G", "G2A", "G->A+G"
        img_size: (width, height)
    """
    print("\n" + "=" * 60)
    print("Mode: {} | query={} gallery={}".format(mode_name, len(query_entries), len(gall_entries)))
    print("=" * 60)

    if len(query_entries) == 0 or len(gall_entries) == 0:
        print("  ⚠ Skipping: empty query or gallery!")
        return None, None, None

    # --- Parse query entries ---
    query_paths = [e[0] for e in query_entries]
    query_pids = np.array([e[1] for e in query_entries])
    query_camids = np.array([e[2] for e in query_entries])
    # Determine modal from aerial/ground
    # is_aerial=True -> IR -> modal=2, is_aerial=False -> RGB -> modal=1
    query_modal = np.array([2 if e[3] else 1 for e in query_entries])

    # --- Parse gallery entries ---
    gall_paths = [e[0] for e in gall_entries]
    gall_pids = np.array([e[1] for e in gall_entries])
    gall_camids = np.array([e[2] for e in gall_entries])
    gall_modal = np.array([2 if e[3] else 1 for e in gall_entries])

    # --- Extract query features ---
    q_rgb_indices = np.where(query_modal == 1)[0]
    q_ir_indices = np.where(query_modal == 2)[0]

    query_feat = np.zeros((len(query_paths), 2048), dtype=np.float32)

    if len(q_rgb_indices) > 0:
        q_rgb_paths = [query_paths[i] for i in q_rgb_indices]
        q_rgb_labels = np.zeros(len(q_rgb_paths))  # dummy labels
        rgb_set = TestData(q_rgb_paths, q_rgb_labels, transform=transform_test, img_size=img_size)
        rgb_loader = data.DataLoader(rgb_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
        rgb_feat = extract_feat_modal(model, rgb_loader, len(q_rgb_paths), modal=1)
        for idx_in_batch, idx_in_query in enumerate(q_rgb_indices):
            query_feat[idx_in_query] = rgb_feat[idx_in_batch]

    if len(q_ir_indices) > 0:
        q_ir_paths = [query_paths[i] for i in q_ir_indices]
        q_ir_labels = np.zeros(len(q_ir_paths))
        ir_set = TestData(q_ir_paths, q_ir_labels, transform=transform_test, img_size=img_size)
        ir_loader = data.DataLoader(ir_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
        ir_feat = extract_feat_modal(model, ir_loader, len(q_ir_paths), modal=2)
        for idx_in_batch, idx_in_query in enumerate(q_ir_indices):
            query_feat[idx_in_query] = ir_feat[idx_in_batch]

    # --- Extract gallery features ---
    g_rgb_indices = np.where(gall_modal == 1)[0]
    g_ir_indices = np.where(gall_modal == 2)[0]

    gall_feat = np.zeros((len(gall_paths), 2048), dtype=np.float32)

    if len(g_rgb_indices) > 0:
        g_rgb_paths = [gall_paths[i] for i in g_rgb_indices]
        g_rgb_labels = np.zeros(len(g_rgb_paths))
        rgb_set = TestData(g_rgb_paths, g_rgb_labels, transform=transform_test, img_size=img_size)
        rgb_loader = data.DataLoader(rgb_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
        rgb_feat = extract_feat_modal(model, rgb_loader, len(g_rgb_paths), modal=1)
        for idx_in_batch, idx_in_gall in enumerate(g_rgb_indices):
            gall_feat[idx_in_gall] = rgb_feat[idx_in_batch]

    if len(g_ir_indices) > 0:
        g_ir_paths = [gall_paths[i] for i in g_ir_indices]
        g_ir_labels = np.zeros(len(g_ir_paths))
        ir_set = TestData(g_ir_paths, g_ir_labels, transform=transform_test, img_size=img_size)
        ir_loader = data.DataLoader(ir_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
        ir_feat = extract_feat_modal(model, ir_loader, len(g_ir_paths), modal=2)
        for idx_in_batch, idx_in_gall in enumerate(g_ir_indices):
            gall_feat[idx_in_gall] = ir_feat[idx_in_batch]

    # --- Compute cosine similarity ---
    distmat = np.matmul(query_feat, np.transpose(gall_feat))

    # --- Evaluate (pass -distmat because eval expects smaller = more similar) ---
    cmc, mAP, mINP = eval_lagper(-distmat, query_pids, gall_pids,
                                  q_camids=query_camids, g_camids=gall_camids)

    print('FC:   Rank-1: {:.2%} | Rank-5: {:.2%} | Rank-10: {:.2%} | Rank-20: {:.2%} | mAP: {:.2%} | mINP: {:.2%}'.format(
        cmc[0], cmc[4], cmc[9], cmc[19], mAP, mINP))

    return cmc, mAP, mINP


def evaluate_lagper(model, data_dir, protocols=ALL_PROTOCOLS, height=288,
                    width=144, batch_size=64, workers=4):
    """Accept LAGPeR_test directly or its sibling LAGPeR_train."""
    data_dir = osp.abspath(osp.expanduser(data_dir))
    if osp.basename(data_dir) == 'LAGPeR_train':
        data_dir = osp.join(osp.dirname(data_dir), 'LAGPeR_test')
    args = SimpleNamespace(batch_size=batch_size, workers=workers)
    normalize = T.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])
    transform_test = T.Compose([
        T.ToPILImage(),
        T.Resize((height, width)),
        T.ToTensor(),
        normalize,
    ])
    results = {}
    for key in protocols:
        path = osp.join(data_dir, PROTOCOL_FILES[key])
        query, gallery = parse_secap_protocol_txt(path, data_dir)
        with open(path, encoding='utf-8') as manifest:
            count = sum(bool(line.strip()) for line in manifest)
        if not query or not gallery or len(query) + len(gallery) != count:
            raise ValueError('Incomplete LAGPeR protocol: ' + path)
        cmc, mAP, mINP = evaluate_mode(
            model, query, gallery, transform_test, args, key, (width, height))
        results[key] = {
            'protocol': key, 'direction': key,
            'query_images': len(query), 'gallery_images': len(gallery),
            'identities': len({e[1] for e in query + gallery if e[1] != -1}),
            'rank1': float(cmc[0]), 'rank5': float(cmc[4]),
            'rank10': float(cmc[9]), 'mAP': float(mAP), 'mINP': float(mINP),
        }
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
    print("LAGPeR results CSV: {}".format(path))
    return path
