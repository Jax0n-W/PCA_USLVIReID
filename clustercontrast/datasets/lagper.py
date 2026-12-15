"""Unlabeled LAGPeR domains following PCLHD2 lag_ir and lag_rgb."""
import os
import os.path as osp
import re

from ..utils.data import BaseImageDataset


class _LAGPeR(BaseImageDataset):
    def __init__(self, root, trial=1, verbose=True, **kwargs):
        super().__init__()
        root = osp.abspath(osp.expanduser(root))
        if osp.basename(root) in ('lagper_ir', 'lagper_rgb'):
            root = osp.dirname(root)
        self.root = self.dataset_dir = root
        # The dataset factory passes trial=0 when no trial is specified.
        self.train_dir = osp.join(root, self.domain, str(trial or 1),
                                  'bounding_box_train')
        self.train = []
        for directory, _, files in os.walk(self.train_dir):
            for name in files:
                if not name.endswith('.jpg'):
                    continue
                match = re.fullmatch(r'\d+_c(\d+)_\d+\.jpg', name)
                if match is None:
                    raise ValueError('Invalid LAGPeR training filename: ' + name)
                rel_path = osp.relpath(osp.join(directory, name), root)
                self.train.append((rel_path, -1, int(match.group(1))))
        if not self.train:
            raise RuntimeError('No training images in ' + self.train_dir)
        self.query, self.gallery = [], []
        self.num_train_pids = 0
        self.num_train_imgs = len(self.train)
        self.num_train_cams = len({t[2] for t in self.train})
        self.num_query_pids = self.num_query_imgs = self.num_query_cams = 0
        self.num_gallery_pids = self.num_gallery_imgs = self.num_gallery_cams = 0
        if verbose:
            print('=> {}: {} unlabeled images, {} cameras'.format(
                type(self).__name__, self.num_train_imgs, self.num_train_cams))

    @property
    def images_dir(self):
        return self.dataset_dir


class lagper_ir(_LAGPeR):
    domain = 'aerial_modify'


class lagper_rgb(_LAGPeR):
    domain = 'ground_modify'
