"""Verification suite for Apple Silicon Metal hardware TMU BC5_RGSnorm KV cache (--kv-dtype bc5)."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models import llama

from mflashkv.generic_kv import make_ssd_prompt_cache
from mflashkv.io_engine import MFlashIOEngine


def test_bc5_tmu_hardware_roundtrip(tmp_path: Path) -> dict:
    """Verify mflashkv_bc5_pack_kv -> Metal TMU mflashkv_bc5_tmu_unpack_kv accuracy."""
    n_pages, n_kv_heads, head_dim = 64, 8, 128
    # 8 * 128 * 4 = 4,096 B exact 4 KiB APFS page (vs 8 KiB FP8, 16 KiB BF16!)
    pb = 4096
    mx.random.seed(123)
    k = mx.random.normal((n_pages * 4, n_kv_heads, head_dim), dtype=mx.bfloat16)
    v = mx.random.normal((n_pages * 4, n_kv_heads, head_dim), dtype=mx.bfloat16)
    mx.eval(k, v)

    with MFlashIOEngine(tmp_path / "bc5_rt.kv", 1, pb, 16, io_threads=4) as eng:
        raw, scales = eng.bc5_pack_kv(
            np.array(k.view(mx.uint16), dtype=np.uint16),
            np.array(v.view(mx.uint16), dtype=np.uint16),
            n_pages,
            n_kv_heads,
            head_dim,
        )
        assert raw.shape == (n_pages, pb)
        assert scales.shape == (n_pages, 2, n_kv_heads)

        k_u16, v_u16 = eng.bc5_tmu_unpack_kv(raw, scales, n_pages, n_kv_heads, head_dim)
        k_dec = mx.array(k_u16).view(mx.bfloat16)  # [H, T, D]
        v_dec = mx.array(v_u16).view(mx.bfloat16)
        k_ref = k.transpose(1, 0, 2)
        v_ref = v.transpose(1, 0, 2)
        k_rel = float(mx.sqrt(mx.mean((k_dec.astype(mx.float32) - k_ref.astype(mx.float32)) ** 2)).item())
        v_rel = float(mx.sqrt(mx.mean((v_dec.astype(mx.float32) - v_ref.astype(mx.float32)) ** 2)).item())
        # Theoretical 3-bit uniform quantization RMSE on N(0,1) 16-elem tiles is ~0.14
        assert k_rel < 0.16 and v_rel < 0.16, f"BC5 TMU RMSE too high: k={k_rel}, v={v_rel}"
    return {"bc5_k_rmse": round(k_rel, 4), "bc5_v_rmse": round(v_rel, 4), "page_bytes": pb}


def test_bc5_tmu_llama_e2e_and_2x_smaller_store(tmp_path: Path) -> dict:
    """Verify --kv-dtype bc5 on real mlx-lm Llama: 2x smaller NVMe bytes vs FP8, trim, cold-restore."""
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=512,
        num_hidden_layers=4,
        intermediate_size=1024,
        num_attention_heads=8,
        num_key_value_heads=8,
        head_dim=128,  # 8 heads x 128 dim -> FP8 = 8 KiB/page, BC5 = 4 KiB/page (exact 2x!)
        rms_norm_eps=1e-6,
        vocab_size=1024,
        tie_word_embeddings=False,
    )
    mx.random.seed(7)
    model = llama.Model(args)
    mx.eval(model.parameters())
    prompt = mx.array(np.random.default_rng(3).integers(5, 900, size=(1, 96), dtype=np.int32))

    fp8_caches, fp8_eng = make_ssd_prompt_cache(model, tmp_path / "fp8.kv", cache_capacity_mb=16, kv_dtype="fp8")
    try:
        l_fp8 = model(prompt, cache=fp8_caches)
        mx.eval(l_fp8)
        fp8_bytes = fp8_eng.stats().kv_bytes_written
    finally:
        fp8_eng.close()

    bc5_kv = tmp_path / "bc5.kv"
    bc5_idx = tmp_path / "bc5.idx"
    bc5_caches, bc5_eng = make_ssd_prompt_cache(model, bc5_kv, cache_capacity_mb=16, kv_dtype="bc5")
    try:
        l_bc5 = model(prompt, cache=bc5_caches)
        mx.eval(l_bc5)
        bc5_bytes = bc5_eng.stats().kv_bytes_written
        assert bc5_bytes * 2 == fp8_bytes, f"Expected BC5 ({bc5_bytes}) == 0.5 * FP8 ({fp8_bytes})"
        assert mx.all(mx.isfinite(l_bc5)).item()

        # Decode 4 tokens + trim + cold-restart restore
        nt = int(mx.argmax(l_bc5[0, -1], axis=-1).item())
        for _ in range(4):
            l = model(mx.array([[nt]], dtype=mx.int32), cache=bc5_caches)
            mx.eval(l)
            nt = int(mx.argmax(l[0, -1], axis=-1).item())
        assert bc5_caches[0].trim(3) == 3
        saved = [c.export_state() for c in bc5_caches]
        bc5_eng.save_session_index(bc5_idx)
    finally:
        bc5_eng.close()

    # Cold-restart restore
    bc5_caches2, bc5_eng2 = make_ssd_prompt_cache(
        model, bc5_kv, cache_capacity_mb=16, kv_dtype="bc5", open_existing=True
    )
    try:
        bc5_eng2.load_session_index(bc5_idx)
        for c, st in zip(bc5_caches2, saved):
            c.restore_state(st)
        l_res = model(mx.array([[nt]], dtype=mx.int32), cache=bc5_caches2)
        mx.eval(l_res)
        assert mx.all(mx.isfinite(l_res)).item()
    finally:
        bc5_eng2.close()

    return {
        "fp8_kv_bytes": fp8_bytes,
        "bc5_kv_bytes": bc5_bytes,
        "compression_vs_fp8": round(fp8_bytes / bc5_bytes, 2),
        "cold_restore_ok": True,
    }


if __name__ == "__main__":
    td = Path(tempfile.mkdtemp(prefix="mflashkv_bc5_"))
    try:
        out = {
            "roundtrip": test_bc5_tmu_hardware_roundtrip(td),
            "llama_e2e": test_bc5_tmu_llama_e2e_and_2x_smaller_store(td),
        }
        print(json.dumps(out, indent=2))
    finally:
        shutil.rmtree(td, ignore_errors=True)
