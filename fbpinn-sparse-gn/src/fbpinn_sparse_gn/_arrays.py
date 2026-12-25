"""Small host/device array helpers shared by several modules.

These used to be duplicated as ``_to_host_array`` in :mod:`compressed_ad` and
``_to_host_int64`` in :mod:`gramian`.  Both are now thin wrappers around
:func:`to_host_array`.
"""

from __future__ import annotations

import jax
import numpy as np

__all__ = ["to_host_array"]


def to_host_array(value, dtype):
    """Return ``value`` as a host NumPy array of the requested dtype.

    Inputs
    ------
    value : array_like or jax.Array
        Array living either on the host or on an accelerator.
    dtype : numpy dtype
        Target dtype of the returned array.

    Outputs
    -------
    ndarray
        Host array of dtype ``dtype``.

    Notes
    -----
    ``jax.device_get`` is skipped when the input is already a NumPy array, so
    the common host-to-host path performs no device synchronisation.
    """
    if isinstance(value, np.ndarray):
        return np.asarray(value, dtype=dtype)

    return np.asarray(jax.device_get(value), dtype=dtype)
