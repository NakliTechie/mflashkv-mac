"""Security and hardening regression tests for autopilot Batches A-D."""

from __future__ import annotations

import json
import tempfile
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

from mflashkv.server import MFlashRunner, make_openai_server


class _MiniLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj_q = nn.Linear(16, 16, bias=False)
        self.proj_k = nn.Linear(16, 16, bias=False)
        self.proj_v = nn.Linear(16, 16, bias=False)
        self.proj_o = nn.Linear(16, 16, bias=False)
        self.self_attn = SimpleNamespace(n_kv_heads=2, head_dim=8)

    def __call__(self, x: mx.array, cache=None) -> mx.array:
        B, S, _ = x.shape
        q = self.proj_q(x).reshape(B, S, 2, 8).transpose(0, 2, 1, 3)
        k = self.proj_k(x).reshape(B, S, 2, 8).transpose(0, 2, 1, 3)
        v = self.proj_v(x).reshape(B, S, 2, 8).transpose(0, 2, 1, 3)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        out = (mx.softmax(q @ k.transpose(0, 1, 3, 2) * (8 ** -0.5), axis=-1) @ v).transpose(0, 2, 1, 3).reshape(B, S, 16)
        return self.proj_o(out)


class _MiniModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(32, 16)
        self.layers = [_MiniLayer()]
        self.head = nn.Linear(16, 32, bias=False)

    def __call__(self, ids: mx.array, cache=None) -> mx.array:
        h = self.emb(ids)
        h = h + self.layers[0](h, cache=cache[0] if cache is not None else None)
        return self.head(h)


class _MiniTok:
    eos_token_id = 31

    def encode(self, s: str) -> list[int]:
        return [1 + (ord(c) % 28) for c in s] or [1]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(65 + (i % 26)) for i in ids)


def _runner(model: _MiniModel, sdir: Path, max_sessions: int = 2) -> MFlashRunner:
    return MFlashRunner.from_loaded(
        model,
        _MiniTok(),
        model_name="mini-test",
        kv_dtype="bf16",
        kv_cache_mb=4,
        prefill_chunk=8,
        session_dir=sdir,
        max_sessions=max_sessions,
        eos_ids={31},
    )


def _post(url: str, body: bytes, headers: dict[str, str] | None = None) -> tuple[int, dict]:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=body, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


def test_batch_a_security_and_session_hardening() -> None:
    mx.random.seed(1)
    model = _MiniModel()
    mx.eval(model.parameters())
    with tempfile.TemporaryDirectory(prefix="mflashkv_ba_") as td:
        sdir = Path(td) / "sessions"
        evil_target = Path(td) / "outside_evil.idx"
        r = _runner(model, sdir, max_sessions=1)
        srv = make_openai_server(r, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            base = f"http://127.0.0.1:{port}"
            # Known-good generation + confined save
            code, res = _post(f"{base}/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "hello world"}],
                "max_tokens": 3,
                "session_id": "good_1",
            }).encode())
            assert code == 200 and res["usage"]["completion_tokens"] == 3

            code, sres = _post(f"{base}/v1/sessions/save", json.dumps({"session_id": "good_1"}).encode())
            assert code == 200 and sres["saved"] is True
            assert Path(sres["index_path"]).parent == sdir

            # H1 Security attack variants (4 distinct variants must ALL fail 400 with zero outside writes)
            c1, _ = _post(f"{base}/v1/sessions/save", json.dumps({"session_id": "good_1", "index_path": str(evil_target)}).encode())
            c2, _ = _post(f"{base}/v1/sessions/save", json.dumps({"session_id": "good_1", "index_path": "../escape.idx"}).encode())
            c3, _ = _post(f"{base}/v1/sessions/save", b"{}", headers={"X-Session-Id": "../../etc/passwd"})
            c4, _ = _post(f"{base}/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "hi"}], "session_id": "all"}).encode())
            assert (c1, c2, c3, c4) == (400, 400, 400, 400), f"Expected all 400, got {(c1, c2, c3, c4)}"
            assert not evil_target.exists()

            # M4: malformed JSON returns 400; max_tokens=0 returns 0 completion tokens
            c_bad, _ = _post(f"{base}/v1/chat/completions", b"{not valid json")
            assert c_bad == 400
            c_zero, r_zero = _post(f"{base}/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 0,
                "session_id": "good_1",
            }).encode())
            assert c_zero == 200 and r_zero["usage"]["completion_tokens"] == 0

            # M5: evict good_1 to disk by creating good_2, then reset_session("all") must wipe disk too
            code2, _ = _post(f"{base}/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "second session"}],
                "max_tokens": 2,
                "session_id": "good_2",
            }).encode())
            assert code2 == 200
            assert (sdir / "sess_good_1.meta.json").exists()
            c_rst, _ = _post(f"{base}/v1/sessions/reset", json.dumps({"session_id": "all"}).encode())
            assert c_rst == 200
            assert not list(sdir.glob("sess_*")), "reset all left persisted session files on disk!"

            # H8: corrupt checkpoint quarantine
            _, _ = _post(f"{base}/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": "corrupt me"}],
                "max_tokens": 2,
                "session_id": "bad_ckpt",
            }).encode())
            r._close_slot(r._sessions.pop("bad_ckpt"), remove_files=False)
            meta_p = sdir / "sess_bad_ckpt.meta.json"
            meta = json.loads(meta_p.read_text())
            meta["checkpoint_gen"] = 999  # Force generation mismatch vs scales.npz
            meta_p.write_text(json.dumps(meta))
            assert r._try_restore_slot_from_disk("bad_ckpt") is None
            assert (sdir / "sess_bad_ckpt.meta.json.corrupt").exists()
        finally:
            srv.shutdown()
            srv.server_close()
            r.close()


def test_batch_d_cli_manifest_and_startup_validation() -> None:
    import io
    from contextlib import redirect_stdout

    import mflashkv
    import mlx_nvme
    from mflashkv import cli

    # S6: unified version
    assert mflashkv.__version__ == mlx_nvme.__version__

    # AR1: manifest.json synced with v0.4 CLI flags & HTTP session endpoints
    manifest = json.loads((Path(__file__).resolve().parent.parent / "manifest.json").read_text())
    assert manifest["tool"] == "mlx-nvme"
    cmds = {c["name"]: c for c in manifest["commands"]}
    assert "--session-dir" in cmds["generate"]["cli"] and "--no-cpp-ops" in cmds["generate"]["cli"]
    assert "--max-sessions" in cmds["serve"]["cli"] and "/v1/sessions/save" in cmds["serve"]["purpose"]

    # S9, M6, AR2: startup validation & fail-closed INDETERMINATE (exit 14) JSON handler
    with tempfile.TemporaryDirectory(prefix="mflashkv_batch_d_") as td:
        fake_llama = Path(td) / "fake_llama"
        fake_llama.mkdir()
        (fake_llama / "config.json").write_text(json.dumps({"model_type": "llama"}))
        sdir = Path(td) / "sessions"

        # S9: --session-dir + --encrypt-kv rejected
        try:
            MFlashRunner(fake_llama, session_dir=sdir, encrypt_pages=True)
            raise AssertionError("Expected ValueError for --session-dir + --encrypt-kv")
        except ValueError as exc:
            assert "--encrypt-kv" in str(exc)

        # M6: --speculative on generic model rejected
        try:
            MFlashRunner(fake_llama, speculative=True)
            raise AssertionError("Expected ValueError for --speculative on generic model")
        except ValueError as exc:
            assert "--speculative" in str(exc)

        # AR2: CLI catches ValueError and emits fail-closed INDETERMINATE (exit 14) JSON
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli.main(["generate", "--model", str(fake_llama), "--prompt", "hi", "--speculative", "--json"])
        assert rc == 14, f"Expected exit 14, got {rc}"
        payload = json.loads(buf.getvalue())
        assert payload["verdict"] == "INDETERMINATE" and "remedy" in payload


def test_batch_g_shared_prefix_fork_and_telemetry() -> None:
    """Verify APFS CoW fork_session + hierarchical level 0 -> 1 -> 2 prefix-hit telemetry."""
    mx.random.seed(99)
    model = _MiniModel()
    mx.eval(model.parameters())
    with tempfile.TemporaryDirectory(prefix="mflashkv_fork_") as td:
        sdir = Path(td) / "sessions"
        r = _runner(model, sdir, max_sessions=4)
        srv = make_openai_server(r, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            base = f"http://127.0.0.1:{port}"
            shared_sys = "SHARED_SYSTEM_CONTEXT_BLOCK_" * 6

            # Level 0: coordinator prefills shared prefix
            c0, r0 = _post(f"{base}/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": shared_sys}],
                "max_tokens": 2,
                "session_id": "coord_l0",
                "agent_level": 0,
            }).encode())
            assert c0 == 200 and r0["mflashkv_stats"]["agent_level"] == 0

            # Level 1: fork via /v1/sessions/fork and extend with worker suffix
            cf, rf = _post(f"{base}/v1/sessions/fork", json.dumps({
                "source_session_id": "coord_l0",
                "target_session_id": "worker_l1",
                "agent_level": 1,
            }).encode())
            assert cf == 200 and rf["forked"] is True and rf["cached_tokens"] > 0

            c1, r1 = _post(f"{base}/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": shared_sys + "TASK_A"}],
                "max_tokens": 2,
                "session_id": "worker_l1",
                "agent_level": 1,
            }).encode())
            assert c1 == 200 and r1["mflashkv_stats"]["cached_prefix_tokens"] > 100
            assert r1["mflashkv_stats"]["prefix_hit_rate"] > 0.8

            # Level 2: implicit fork_from on /v1/chat/completions
            c2, r2 = _post(f"{base}/v1/chat/completions", json.dumps({
                "messages": [{"role": "user", "content": shared_sys + "TASK_A_SUB"}],
                "max_tokens": 2,
                "session_id": "sub_l2",
                "fork_from": "worker_l1",
                "agent_level": 2,
            }).encode())
            assert c2 == 200 and r2["mflashkv_stats"]["cached_prefix_tokens"] > 100
            assert r2["mflashkv_stats"]["agent_level"] == 2

            with urllib.request.urlopen(f"{base}/v1/sessions") as resp:
                sdata = json.loads(resp.read().decode())
            telem = sdata["prefix_telemetry"]
            assert "0" in telem and "1" in telem and "2" in telem
            assert telem["1"]["hit_rate"] > 0.8 and telem["2"]["hit_rate"] > 0.8
        finally:
            srv.shutdown()
            srv.server_close()
            r.close()


if __name__ == "__main__":
    test_batch_a_security_and_session_hardening()
    test_batch_d_cli_manifest_and_startup_validation()
    test_batch_g_shared_prefix_fork_and_telemetry()
    print("PASS: test_autopilot_hardening (Batch A + Batch D + Batch G)")
