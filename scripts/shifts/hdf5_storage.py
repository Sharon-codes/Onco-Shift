"""
HDF5 Storage & Schema Extension for Phase 2 MAX
Location: ~/Desktop/MH4H/scripts/shifts/hdf5_storage.py
Author: Sharon Melhi

Implements chunked and compressed HDF5 audit database storage:
  ├── Attributes: epsilon, w1_distance, gromov_wasserstein, svcca_alignment,
  │               st_iou_alignment, activation_patch_causal_effect,
  │               epistemic_uncertainty, conformal_coverage_gap
  └── Datasets: embeddings, attention_maps, class_probabilities
"""

import os
import h5py
import numpy as np
from typing import Dict, Any, Optional

DEFAULT_H5_PATH = os.path.expanduser("~/Desktop/MH4H/results/mh4h_phase2_audit.h5")
UPDATED_DATASET_H5 = os.path.expanduser("~/Desktop/MH4H/updated_dataset/phase2_audit.h5")


def save_audit_record(
    h5_path: str,
    group_name: str,
    attributes: Dict[str, Any],
    embeddings: np.ndarray,
    attention_maps: Optional[np.ndarray] = None,
    class_probabilities: Optional[np.ndarray] = None,
    compression: str = "gzip"
):
    """
    Save audit evaluation metrics and latent arrays into chunked HDF5 storage.
    """
    os.makedirs(os.path.dirname(os.path.abspath(h5_path)), exist_ok=True)
    
    with h5py.File(h5_path, "a") as f:
        # Create or retrieve target group
        if group_name in f:
            grp = f[group_name]
        else:
            grp = f.create_group(group_name)

        # Store attributes
        for key, val in attributes.items():
            grp.attrs[key] = float(val) if isinstance(val, (int, float, np.floating, np.integer)) else str(val)

        # Helper to create or overwrite dataset with chunking
        def _set_dataset(name: str, data: np.ndarray):
            data_arr = np.asarray(data, dtype=np.float32)
            if name in grp:
                del grp[name]
            grp.create_dataset(
                name,
                data=data_arr,
                chunks=True,
                compression=compression,
                compression_opts=4 if compression == "gzip" else None
            )

        _set_dataset("embeddings", embeddings)

        if attention_maps is not None:
            _set_dataset("attention_maps", attention_maps)

        if class_probabilities is not None:
            _set_dataset("class_probabilities", class_probabilities)

    print(f"[HDF5 Storage] Successfully saved audit record '{group_name}' to {h5_path}")


def load_audit_record(h5_path: str, group_name: str) -> Dict[str, Any]:
    """Load audit record and attributes from HDF5."""
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"HDF5 file {h5_path} does not exist.")

    result = {"attributes": {}}
    with h5py.File(h5_path, "r") as f:
        if group_name not in f:
            raise KeyError(f"Group {group_name} not found in {h5_path}")
        grp = f[group_name]
        for k, v in grp.attrs.items():
            result["attributes"][k] = v
        for ds in grp.keys():
            result[ds] = grp[ds][:]
    return result
