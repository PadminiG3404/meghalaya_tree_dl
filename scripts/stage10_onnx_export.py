"""
stage10_onnx_export.py
======================
Stage 10: Export best checkpoint to ONNX and verify inference.

Wraps MeghalayaTreeModel in a tensor-input facade (ONNX requires tensor
inputs, not dict inputs) and exports to checkpoints/model.onnx.
Verifies that ONNX Runtime gives outputs matching PyTorch within 1e-3.

Gates
-----
10A  best_model.pt loads; model enters eval mode
10B  ONNX export completes (checkpoints/model.onnx written)
10C  ONNX model loads via onnxruntime (valid, no schema error)
10D  ONNX inference runs; output shapes match PyTorch
10E  Max abs difference between PyTorch and ONNX outputs < 1e-3

Usage
-----
    pip install onnx onnxruntime
    cd "F:/Padmini Works/Projects/New Project/meghalaya_tree_dl"
    python scripts/stage10_onnx_export.py
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn

from configs import load_config
from main import build_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("stage10")

CONFIG_PATH = ROOT / "configs" / "config.yaml"
CKPT_PATH   = ROOT / "checkpoints" / "best_model.pt"
ONNX_PATH   = ROOT / "checkpoints" / "model.onnx"

CHECKS_TOTAL = 0
CHECKS_PASS  = 0


def chk(label: str, condition: bool, detail: str = "") -> None:
    global CHECKS_TOTAL, CHECKS_PASS
    CHECKS_TOTAL += 1
    status = "PASS" if condition else "FAIL"
    suffix = f"  [{detail}]" if detail else ""
    print(f"  [{status}] {label}{suffix}")
    if condition:
        CHECKS_PASS += 1


import torch.nn.functional as F


class _GlobalAvgPool3d(nn.Module):
    """ONNX-compatible global average pooling via ReduceMean.

    Replaces ``nn.AdaptiveAvgPool3d(1)`` which fails ONNX export when
    spatial dims are asymmetric (e.g., 2×2×4).  Uses ``Tensor.mean()``
    which maps to the well-supported ONNX ``ReduceMean`` operator.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(2, 3, 4), keepdim=True)


class _SpectralAdaptivePool(nn.Module):
    """Exact ONNX-compatible replacement for AdaptiveAvgPool3d((4,4,4)).

    Designed for input shape ``(B, C, 17, 16, 16)`` — the output of the
    3D-CNN backbone after MaxPool3d halves 34 spectral bands to 17.

    PyTorch's adaptive avg-pool windows for (input=17, output=4) are:
        i=0: [0:5]   i=1: [4:9]   i=2: [8:13]   i=3: [12:17]
    For spatial (input=16, output=4): non-overlapping [i*4:(i+1)*4].

    All ops (Slice, ReduceMean, Concat, AveragePool, Reshape) are fully
    supported by ONNX opset 17.  Output is numerically identical to
    PyTorch's AdaptiveAvgPool3d((4,4,4)) on this fixed input size.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, 17, 16, 16)
        # Step 1 — spectral dim: 4 overlapping windows of width 5, stride 4
        x_sp = torch.stack([
            x[:, :, 0:5,   :, :].mean(dim=2),
            x[:, :, 4:9,   :, :].mean(dim=2),
            x[:, :, 8:13,  :, :].mean(dim=2),
            x[:, :, 12:17, :, :].mean(dim=2),
        ], dim=2)                                     # (B, C, 4, 16, 16)

        # Step 2 — spatial dims: non-overlapping 4×4 average pool
        B, C, D, H, W = x_sp.shape                   # D=4, H=W=16
        x_flat = x_sp.reshape(B * C * D, 1, H, W)
        x_pool = F.avg_pool2d(x_flat, kernel_size=4, stride=4)  # (B*C*4, 1, 4, 4)
        return x_pool.reshape(B, C, D, 4, 4)          # (B, C, 4, 4, 4)


# ---------------------------------------------------------------------------
# ONNX-compatible wrapper
# ---------------------------------------------------------------------------

class _ONNXWrapper(nn.Module):
    """Strips the dict interface from MeghalayaTreeModel for ONNX tracing.

    ONNX export requires tensor-valued inputs and outputs. This thin
    wrapper converts positional tensor args to the expected batch dict
    and flattens dict outputs to a tuple.

    Inputs
    ------
    hs_patch     : (B, 34, 32, 32) float32
    lidar_voxel  : (B,  4, 16, 16, 32) float32

    Outputs (tuple, in fixed order)
    -------
    species_logits : (B, num_classes) float32
    height         : (B, 1) float32
    crown          : (B, 1) float32
    agb            : (B, 1) float32
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        hs_patch: torch.Tensor,
        lidar_voxel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = {"hs_patch": hs_patch, "lidar_voxel": lidar_voxel}
        out   = self.model(batch)
        return out["species"], out["height"], out["crown"], out["agb"]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 70)
    print("STAGE 10 — ONNX Export + Inference Verification")
    print("=" * 70)

    device = torch.device("cpu")   # export on CPU for universality
    log.info("Export device: CPU (universal ONNX compatibility)")

    cfg = load_config(str(CONFIG_PATH))
    dc  = cfg["data"]

    # ------------------------------------------------------------------
    print("\n--- 10A: Load checkpoint ---")
    # ------------------------------------------------------------------
    if not CKPT_PATH.exists():
        chk("10A: best_model.pt exists", False, str(CKPT_PATH))
        _summary()
        return

    chk("10A: best_model.pt found", True, str(CKPT_PATH))

    try:
        model = build_model(cfg).to(device)
        state = torch.load(CKPT_PATH, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state"])
        model.eval()
        ep = state.get("epoch", "?")
        vf = state.get("val_f1", "?")
        chk("10A: Checkpoint loaded, model in eval mode",
            True, f"epoch={ep}  val_f1={vf}")
        log.info("Model loaded (epoch=%s  val_f1=%s)", ep, vf)
    except Exception as exc:
        chk("10A: Checkpoint loaded, model in eval mode", False, str(exc))
        _summary()
        return

    # Wrap for ONNX
    wrapper = _ONNXWrapper(model).eval()

    # Dummy inputs: batch size = 1
    B     = 1
    C_hs  = dc["hyperspectral_channels"]        # 34
    H_hs  = dc["patch_size"]                    # 32
    C_lid = dc["lidar_voxel_channels"]          # 4
    VH    = dc["lidar_voxel_h"]                 # 16
    VW    = dc["lidar_voxel_w"]                 # 16
    VD    = dc["lidar_voxel_d"]                 # 32

    hs_dummy    = torch.randn(B, C_hs, H_hs, H_hs)
    lidar_dummy = torch.randn(B, C_lid, VH, VW, VD)

    # ------------------------------------------------------------------
    print("\n--- 10B: ONNX export ---")
    # ------------------------------------------------------------------
    try:
        import onnx  # noqa: F401  — only checking availability
    except ImportError:
        print("  [SKIP] onnx not installed. Run: pip install onnx onnxruntime")
        chk("10B: ONNX export completes", False, "onnx not installed")
        _summary()
        return

    # Patch BOTH AdaptiveAvgPool3d layers → ONNX-compatible equivalents
    # 1. SpectralSpatial3DCNN: AdaptiveAvgPool3d((4,4,4)) on input (17,16,16)
    #    → exact replacement via stack+mean + avg_pool2d
    # 2. LiDAREncoder:          AdaptiveAvgPool3d(1) on input (2,2,4)
    #    → global ReduceMean (always ONNX-compatible)
    log.info("Patching CNN adaptive_pool → _SpectralAdaptivePool")
    log.info("Patching LiDAR pool       → _GlobalAvgPool3d")
    wrapper.model.cnn.adaptive_pool     = _SpectralAdaptivePool()
    wrapper.model.lidar_encoder.pool    = _GlobalAvgPool3d()

    # PyTorch reference output (computed AFTER pool patch to match ONNX)
    with torch.no_grad():
        pt_species, pt_height, pt_crown, pt_agb = wrapper(hs_dummy, lidar_dummy)

    log.info(
        "PyTorch shapes: species=%s  height=%s  crown=%s  agb=%s",
        tuple(pt_species.shape), tuple(pt_height.shape),
        tuple(pt_crown.shape),   tuple(pt_agb.shape),
    )

    try:
        torch.onnx.export(
            wrapper,
            args         = (hs_dummy, lidar_dummy),
            f            = str(ONNX_PATH),
            input_names  = ["hs_patch", "lidar_voxel"],
            output_names = ["species_logits", "height", "crown", "agb"],
            opset_version      = 17,
            do_constant_folding = True,
            dynamic_axes = {
                "hs_patch":      {0: "batch"},
                "lidar_voxel":   {0: "batch"},
                "species_logits":{0: "batch"},
                "height":        {0: "batch"},
                "crown":         {0: "batch"},
                "agb":           {0: "batch"},
            },
        )
        onnx_size_mb = ONNX_PATH.stat().st_size / 1e6
        chk("10B: ONNX export completed",
            ONNX_PATH.exists(),
            f"{ONNX_PATH.name}  ({onnx_size_mb:.1f} MB)")
        log.info("ONNX written: %s  (%.1f MB)", ONNX_PATH, onnx_size_mb)
    except Exception as exc:
        chk("10B: ONNX export completed", False, str(exc))
        _summary()
        return

    # ------------------------------------------------------------------
    print("\n--- 10C: ONNX model validation ---")
    # ------------------------------------------------------------------
    try:
        import onnx as onnx_lib
        onnx_model = onnx_lib.load(str(ONNX_PATH))
        onnx_lib.checker.check_model(onnx_model)
        n_nodes = len(onnx_model.graph.node)
        chk("10C: ONNX model passes checker", True, f"{n_nodes} graph nodes")
        log.info("ONNX checker passed — %d nodes", n_nodes)
    except Exception as exc:
        chk("10C: ONNX model passes checker", False, str(exc))
        _summary()
        return

    # ------------------------------------------------------------------
    print("\n--- 10D-10E: ONNX Runtime inference + output match ---")
    # ------------------------------------------------------------------
    try:
        import onnxruntime as ort  # type: ignore[import]
    except ImportError:
        print("  [SKIP] onnxruntime not installed. Run: pip install onnxruntime")
        chk("10D: ONNX inference runs", False, "onnxruntime not installed")
        _summary()
        return

    try:
        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3   # suppress verbose ORT logs
        sess = ort.InferenceSession(
            str(ONNX_PATH),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

        ort_inputs = {
            "hs_patch":    hs_dummy.numpy(),
            "lidar_voxel": lidar_dummy.numpy(),
        }
        ort_outputs = sess.run(None, ort_inputs)
        ort_species, ort_height, ort_crown, ort_agb = ort_outputs

        chk("10D: ONNX inference runs",
            True,
            f"species={ort_species.shape}  height={ort_height.shape}")

    except Exception as exc:
        chk("10D: ONNX inference runs", False, str(exc))
        _summary()
        return

    # 10E: numerical agreement
    pt_np = {
        "species": pt_species.detach().numpy(),
        "height":  pt_height.detach().numpy(),
        "crown":   pt_crown.detach().numpy(),
        "agb":     pt_agb.detach().numpy(),
    }
    ort_np = {
        "species": ort_species,
        "height":  ort_height,
        "crown":   ort_crown,
        "agb":     ort_agb,
    }
    ATOL = 1e-3
    all_match = True
    for key in ("species", "height", "crown", "agb"):
        max_diff = float(np.max(np.abs(pt_np[key] - ort_np[key])))
        shapes_match = (pt_np[key].shape == ort_np[key].shape)
        matches = shapes_match and (max_diff < ATOL)
        all_match = all_match and matches
        log.info(
            "%s — shape_match=%s  max_abs_diff=%.2e  (<%.0e=%s)",
            key, shapes_match, max_diff, ATOL, "OK" if max_diff < ATOL else "FAIL",
        )
        chk(
            f"10E: {key} output matches (atol={ATOL:.0e})",
            matches,
            f"max_diff={max_diff:.2e}  shapes: PT={pt_np[key].shape} ORT={ort_np[key].shape}",
        )

    if all_match:
        print(f"\n  [OK] ONNX outputs match PyTorch within atol={ATOL:.0e} for all tasks.")
    print(f"\n  ONNX model saved: {ONNX_PATH}")
    print(f"  Load with: onnxruntime.InferenceSession('{ONNX_PATH.name}')")

    _summary()


def _summary() -> None:
    global CHECKS_TOTAL, CHECKS_PASS
    print()
    bar = "=" * 70
    print(bar)
    if CHECKS_PASS == CHECKS_TOTAL:
        print(f"  STAGE 10 PASSED — {CHECKS_PASS}/{CHECKS_TOTAL} checks")
    else:
        print(f"  STAGE 10 FAILED — {CHECKS_PASS}/{CHECKS_TOTAL} checks")
    print(bar)


if __name__ == "__main__":
    main()
