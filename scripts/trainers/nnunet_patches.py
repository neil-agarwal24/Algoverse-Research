"""
Runtime patches for nnUNet v2.1 compatibility.

These patches fix:
1. PyTorch 2.7+ removed the `verbose` parameter from LRScheduler.__init__
2. blosc2 .b2nd data format support (our preprocessed data uses this)
3. Proper case identifier discovery for .b2nd files

Applied once at import time by train.py / predict.py — no library files modified.
"""

import os
import importlib
import numpy as np


def patch_polylr():
    """Fix PolyLRScheduler for PyTorch 2.7+ (removed verbose param)."""
    from torch.optim.lr_scheduler import _LRScheduler
    from nnunetv2.training.lr_scheduler import polylr

    class PolyLRSchedulerPatched(_LRScheduler):
        def __init__(self, optimizer, initial_lr: float, max_steps: int,
                     exponent: float = 0.9, current_step: int = None):
            self.optimizer = optimizer
            self.initial_lr = initial_lr
            self.max_steps = max_steps
            self.exponent = exponent
            self.ctr = 0
            super().__init__(optimizer, current_step if current_step is not None else -1)

        def step(self, current_step=None):
            if current_step is None or current_step == -1:
                current_step = self.ctr
                self.ctr += 1
            new_lr = self.initial_lr * (1 - current_step / self.max_steps) ** self.exponent
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = new_lr

    polylr.PolyLRScheduler = PolyLRSchedulerPatched


def patch_blosc2_dataset():
    """Patch nnUNetDataset to support .b2nd (blosc2) data format."""
    try:
        import blosc2
        HAS_BLOSC2 = True
    except ImportError:
        HAS_BLOSC2 = False
        return  # No blosc2 available, nothing to patch

    from batchgenerators.utilities.file_and_folder_operations import join, isfile, load_pickle
    from nnunetv2.training.dataloading import nnunet_dataset as ds_module
    from nnunetv2.training.dataloading import utils as utils_module

    # --- Patch get_case_identifiers ---
    _orig_get_case_identifiers = utils_module.get_case_identifiers

    def get_case_identifiers_patched(folder: str):
        """Find case identifiers from .b2nd or .npz files."""
        case_ids = [i[:-5] for i in os.listdir(folder)
                    if i.endswith(".b2nd") and not i.endswith("_seg.b2nd")
                    and (i.find("segFromPrevStage") == -1)]
        if not case_ids:
            case_ids = _orig_get_case_identifiers(folder)
        return case_ids

    utils_module.get_case_identifiers = get_case_identifiers_patched
    # Also update the reference in nnunet_dataset module
    ds_module.get_case_identifiers = get_case_identifiers_patched

    # --- Patch unpack_dataset to skip blosc2 ---
    _orig_unpack = utils_module.unpack_dataset

    def unpack_dataset_patched(folder, unpack_segmentation=True, overwrite_existing=False, num_processes=8):
        """Skip unpacking for blosc2 .b2nd files."""
        b2nd_files = [f for f in os.listdir(folder) if f.endswith('.b2nd') and not f.endswith('_seg.b2nd')]
        if b2nd_files:
            return  # blosc2 files don't need unpacking
        return _orig_unpack(folder, unpack_segmentation, overwrite_existing, num_processes)

    utils_module.unpack_dataset = unpack_dataset_patched

    # --- Patch nnUNetDataset class ---
    OrigDataset = ds_module.nnUNetDataset

    class nnUNetDatasetBlosc2(OrigDataset):
        """nnUNetDataset with blosc2 .b2nd support."""

        def __init__(self, folder, case_identifiers=None,
                     num_images_properties_loading_threshold=0,
                     folder_with_segs_from_previous_stage=None):
            # Must call object.__init__ to avoid super().__init__ which
            # doesn't know about b2nd. We replicate the logic here.
            object.__init__(self)

            if case_identifiers is None:
                case_identifiers = get_case_identifiers_patched(folder)
            case_identifiers.sort()

            self.dataset = {}
            self._use_b2nd = (HAS_BLOSC2 and len(case_identifiers) > 0
                              and os.path.isfile(join(folder, "%s.b2nd" % case_identifiers[0])))

            for c in case_identifiers:
                self.dataset[c] = {}
                if self._use_b2nd:
                    self.dataset[c]['data_file'] = join(folder, "%s.b2nd" % c)
                    self.dataset[c]['seg_file'] = join(folder, "%s_seg.b2nd" % c)
                else:
                    self.dataset[c]['data_file'] = join(folder, "%s.npz" % c)
                self.dataset[c]['properties_file'] = join(folder, "%s.pkl" % c)
                if folder_with_segs_from_previous_stage is not None:
                    self.dataset[c]['seg_from_prev_stage_file'] = join(
                        folder_with_segs_from_previous_stage, "%s.npz" % c)

            if len(case_identifiers) <= num_images_properties_loading_threshold:
                for i in self.dataset.keys():
                    self.dataset[i]['properties'] = load_pickle(self.dataset[i]['properties_file'])

            self.keep_files_open = ('nnUNet_keep_files_open' in os.environ.keys()) and \
                                   (os.environ['nnUNet_keep_files_open'].lower() in ('true', '1', 't'))

        def load_case(self, key):
            entry = self[key]
            if getattr(self, '_use_b2nd', False):
                if 'open_data_file' in entry.keys():
                    data = entry['open_data_file']
                else:
                    data = np.asarray(blosc2.open(entry['data_file']))
                    if self.keep_files_open:
                        self.dataset[key]['open_data_file'] = data
                if 'open_seg_file' in entry.keys():
                    seg = entry['open_seg_file']
                else:
                    seg = np.asarray(blosc2.open(entry['seg_file']))
                    if self.keep_files_open:
                        self.dataset[key]['open_seg_file'] = seg
                if 'seg_from_prev_stage_file' in entry.keys():
                    seg_prev_file = entry['seg_from_prev_stage_file']
                    if isfile(seg_prev_file[:-4] + ".npy"):
                        seg_prev = np.load(seg_prev_file[:-4] + ".npy", 'r')
                    else:
                        seg_prev = np.load(seg_prev_file)['seg']
                    seg = np.vstack((seg, seg_prev[None]))
                return data, seg, entry['properties']
            # Fall through to original npz loading
            return super().load_case(key)

    # Replace the class in the module so all imports get our version
    ds_module.nnUNetDataset = nnUNetDatasetBlosc2


def apply_all_patches():
    """Apply all runtime patches. Safe to call multiple times (idempotent)."""
    if getattr(apply_all_patches, '_applied', False):
        return
    patch_polylr()
    patch_blosc2_dataset()
    apply_all_patches._applied = True
    print("[nnunet_patches] All runtime patches applied (PyTorch compat + blosc2 support)")
