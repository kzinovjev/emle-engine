# SPDX-FileCopyrightText: 2023-2026 The EMLE-Engine developers
# SPDX-License-Identifier: MIT

"""
EnergyEMLEMACE models evaluated with the CUDA kernels of Symmetrix
(https://github.com/wcwitt/symmetrix), from the JSON file written by
emle-mace-extract-symmetrix.

The kernels are compiled the first time they are needed, from emle/_csrc and
the sources of Symmetrix, which the environment variable SYMMETRIX_SOURCE must
point to: until Symmetrix can keep the second layer's L > 0, a clone of the
branch second-layer-outputs of https://github.com/kzinovjev/symmetrix. They
support non-periodic configurations of real atoms (no padding), every pair of
which is a candidate neighbour.
"""

__all__ = ["SymmetrixEMLEMACE"]

import glob as _glob
import json as _json
import os as _os

import torch as _torch

from torch import Tensor
from typing import Dict, List, Optional

_loaded = False


def _load_ops(verbose=False):
    global _loaded
    if _loaded:
        return
    from torch.utils import cpp_extension as _cpp_extension

    source = _os.environ.get("SYMMETRIX_SOURCE")
    if source is None:
        raise RuntimeError(
            "Set SYMMETRIX_SOURCE to a clone of the branch second-layer-outputs "
            "of https://github.com/kzinovjev/symmetrix"
        )
    here = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "_csrc")
    archs = sorted(
        "%d%d" % _torch.cuda.get_device_capability(i)
        for i in range(_torch.cuda.device_count())
    )
    _cpp_extension.load(
        name="emle_symmetrix_cuda_" + "_".join(archs),
        sources=[
            _os.path.join(here, "symmetrix_ops.cpp"),
            _os.path.join(here, "symmetrix.cu"),
        ],
        extra_include_paths=[
            _os.path.join(source, "libsymmetrix", "source"),
            _os.path.join(source, "symmetrix", "source", "cpp", "mace_foundation"),
        ]
        + _glob.glob(
            _os.path.join(_cpp_extension.CUDA_HOME, "targets", "*", "include")
        ),
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++20",
            "--expt-relaxed-constexpr",
            "--use_fast_math",
        ],
        extra_ldflags=["-lcublas"],
        is_python_module=False,
        verbose=verbose,
    )
    _loaded = True


class SymmetrixEMLEMACE(_torch.nn.Module):
    """
    Stand-in for an EnergyEMLEMACE model: the features of the two layers come
    from torch.ops.emle_symmetrix.backbone and the readouts are applied here.
    """

    def __init__(self, file, dtype=_torch.float32):
        super().__init__()
        _load_ops()
        with open(file) as f:
            js = _json.load(f)
        emle = js["emle"]
        if emle["version"] != 1:
            raise ValueError(f"Unsupported version of the EMLE data in '{file}'")
        num_out: List[int] = emle["num_out"]
        if any(n != 1 for n in num_out[1:]):
            raise ValueError("Expected one output channel for each L > 0")

        self._file = _os.path.abspath(file)
        self._L: int = emle["L_out"]
        self.max_static_L: int = emle["L_out"]
        self._num_hidden: List[int] = emle["readout_2_num_hidden"]
        self._c_scalars: float = emle["readout_2_scale_factor"]
        self._c_gates: float = emle["readout_2_gate_scale_factor"]
        columns = emle["columns"]
        self._col_s: int = columns["valence_widths"]
        self._col_q_core: int = columns["core_charges"]
        self._col_q: int = columns["charges"]
        self._col_k_alpha: int = columns["k_alpha"]
        self.use_flexible_alpha: bool = columns["k_alpha"] >= 0

        def buffer(name, value, dt=dtype):
            self.register_buffer(name, _torch.tensor(value, dtype=dt))

        buffer("atomic_numbers", js["atomic_numbers"], _torch.int64)
        buffer("r_max", js["r_cut"], _torch.float64)
        buffer("a_Thole", emle["a_Thole"])
        buffer("elements_alpha_v_ratios", emle["alpha_v_ratios"])
        buffer("_quad_to_cartesian", emle["quadrupole_to_cartesian"])

        # Weights for each (L, M) component, padded with zeros to a common shape.
        L = self._L
        l_of_lm = [l for l in range(L + 1) for _ in range(2 * l + 1)]

        def padded(key, shape):
            out = _torch.zeros(len(l_of_lm), *shape, dtype=dtype)
            for lm, l in enumerate(l_of_lm):
                w = _torch.tensor(emle[key][l], dtype=dtype)
                out[lm, : w.shape[0], : w.shape[1]] = w
            return out

        # Symmetrix uses the vector from an atom to its neighbour, MACE the
        # opposite one, so that features of odd L have the opposite sign.
        buffer("_sign", [[[(-1.0) ** l] for l in l_of_lm]])
        C = js["num_channels"]
        n_hidden = sum(self._num_hidden)
        self.register_buffer(
            "_H2_M0",
            _torch.tensor(emle["H2_weights_for_M0"], dtype=dtype)[:, l_of_lm],
        )
        self.register_buffer("_H2_M1", padded("H2_weights_for_M1", (C, C)))
        self.register_buffer("_readout_1", padded("readout_1_weights", (C, num_out[0])))
        self.register_buffer("_weights_1", padded("readout_2_weights_1", (C, n_hidden)))
        self.register_buffer(
            "_weights_2",
            padded("readout_2_weights_2", (max(self._num_hidden), num_out[0])),
        )

        # Per-element caps [2, T] (lo, hi); hi = lo = 0 where there is no cap.
        T = len(js["atomic_numbers"])
        for name in ("valence_widths", "core_charges", "charges"):
            cap = emle[name + "_cap"]
            buffer("_cap_" + name, [[0.0] * T] * 2 if cap is None else cap)
        self._has_cap: Dict[str, bool] = {
            name: emle[name + "_cap"] is not None
            for name in ("valence_widths", "core_charges", "charges")
        }
        fixed = emle["core_charges_fixed"]
        self._fixed_q_core: bool = fixed is not None
        buffer("_q_core_fixed", [0.0] * T if fixed is None else fixed)
        k_cap = emle["k_alpha_cap"]
        self._k_alpha_cap: List[float] = [] if k_cap is None else k_cap

    def _capped(self, x: Tensor, name: str, cap: Tensor, types: Tensor) -> Tensor:
        if not self._has_cap[name]:
            return x
        lo = cap[0][types]
        w = cap[1][types] - lo
        return lo + w * _torch.sigmoid(4.0 * x / w)

    def forward(
        self, data: Dict[str, Tensor], compute_force: bool = False
    ) -> Dict[str, Optional[Tensor]]:
        positions = data["positions"]
        types = data["node_attrs"].argmax(dim=1)
        n = positions.shape[0]
        # Padding atoms, with no element, get -1, which the backbone rejects.
        numbers = self.atomic_numbers[types].masked_fill(
            data["node_attrs"].sum(dim=1) == 0, -1
        )
        # "state" is the index of the configuration in its batch: the backbone
        # keeps the atoms of each one, since it can't read them during CUDA
        # graph capture.
        M0, M1, rows = _torch.ops.emle_symmetrix.backbone(
            self._file, int(data["state"]), numbers, positions
        )

        # [n, (L+1)^2, C] in the order of the atoms
        C = M0.shape[1]
        blocks_0: List[Tensor] = []
        blocks_1: List[Tensor] = []
        for l in range(self._L + 1):
            a, b = n * l * l, n * (l + 1) * (l + 1)
            blocks_0.append(M0[a:b].view(n, 2 * l + 1, C))
            blocks_1.append(M1[a:b].view(n, 2 * l + 1, C))
        M0 = _torch.cat(blocks_0, dim=1)[rows] * self._sign
        M1 = _torch.cat(blocks_1, dim=1)[rows] * self._sign

        # See emle_mace.tools.extract_symmetrix.extract_emle_readouts.
        H2 = _torch.einsum("nmc,mcd->nmd", M1, self._H2_M1) + _torch.einsum(
            "nmc,nmcd->nmd", M0, self._H2_M0[types]
        )
        out = _torch.einsum("nmc,mco->nmo", M0, self._readout_1)
        hidden = _torch.einsum("nmc,mch->nmh", H2, self._weights_1)
        nh = self._num_hidden
        scalars = out[:, 0] + (
            self._c_scalars * _torch.nn.functional.silu(hidden[:, 0, : nh[0]])
        ) @ self._weights_2[0, : nh[0]]
        vectors: List[Tensor] = []
        offset = nh[0]
        for l in range(1, self._L + 1):
            gates = self._c_gates * _torch.nn.functional.silu(
                hidden[:, 0, offset : offset + nh[l]]
            )
            offset += nh[l]
            lm = _torch.arange(l * l, (l + 1) * (l + 1), device=positions.device)
            gated = hidden[:, l * l : (l + 1) * (l + 1), : nh[l]] * gates[:, None, :]
            vectors.append(
                out[:, l * l : (l + 1) * (l + 1), 0]
                + _torch.einsum("nmh,mh->nm", gated, self._weights_2[lm, : nh[l], 0])
            )

        s = self._capped(
            scalars[:, self._col_s], "valence_widths", self._cap_valence_widths, types
        )
        if self._fixed_q_core:
            q_core = self._q_core_fixed[types]
        else:
            q_core = self._capped(
                scalars[:, self._col_q_core],
                "core_charges",
                self._cap_core_charges,
                types,
            )
        q = self._capped(scalars[:, self._col_q], "charges", self._cap_charges, types)
        q = q - (q.sum() - data["total_charge"]) / n
        if self._col_k_alpha < 0:
            k_alpha = _torch.ones_like(s)
        elif len(self._k_alpha_cap) == 0:
            k_alpha = (1.0 + scalars[:, self._col_k_alpha]) ** 2
        else:
            lo, hi, a, z0 = self._k_alpha_cap
            k_alpha = lo + (hi - lo) * _torch.sigmoid(
                a * scalars[:, self._col_k_alpha] + z0
            )

        mu: Optional[Tensor] = None
        theta: Optional[Tensor] = None
        if self._L >= 1:
            mu = vectors[0]
        if self._L >= 2:
            theta = _torch.einsum("kij,nk->nij", self._quad_to_cartesian, vectors[1])
        return {
            "interaction_energy": scalars[:, 0].sum().view(1),
            "valence_widths": s,
            "core_charges": q_core,
            "charges": q,
            "atomic_dipoles": mu,
            "atomic_quadrupoles": theta,
            "k_alpha": k_alpha,
        }
