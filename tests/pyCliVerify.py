"""`deepity inspect`, `deepity convert` and the conversions behind them.

  OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0 uv run python tests/pyCliVerify.py
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import deepity as dp  # noqa: E402
from deepity import cli  # noqa: E402

failures = 0


def check(ok, what):
    global failures
    print(("  [PASSED] " if ok else "  [FAILED] ") + what)
    failures += not ok


def run(*args):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(args))
    return code, out.getvalue(), err.getvalue()


rng = np.random.default_rng(0)
tensors = {"layers.0.weight": rng.standard_normal((10, 12)).astype(np.float32), "layers.0.bias": rng.standard_normal(10).astype(np.float32),
           "layers.1.weight": rng.standard_normal((4, 10)).astype(np.float32)}
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "m.safetensors")
    dp.write_tensors(path, tensors, {"origin": "test"})

    print("--- inspect ---")
    code, out, _ = run("inspect", path)
    check(code == 0 and "layers.0.weight" in out and "verified" in out, "inspect prints tensors and hash status")
    code, out, _ = run("inspect", path, "--json")
    info = json.loads(out)
    check(code == 0 and info["format"] == "safetensors" and info["tensor_count"] == len(info["tensors"]), "inspect --json is valid JSON")
    code, _, err = run("inspect", os.path.join(tmp, "missing.safetensors"))
    check(code == 1 and "error" in err, "inspect reports a missing file with exit code 1")
    raw = bytearray(open(path, "rb").read())
    raw[-1] ^= 1
    open(os.path.join(tmp, "corrupt.safetensors"), "wb").write(raw)
    check(run("inspect", os.path.join(tmp, "corrupt.safetensors"))[0] == 1, "inspect rejects a corrupted file")
    check(run("inspect", os.path.join(tmp, "corrupt.safetensors"), "--no-verify")[0] == 0, "--no-verify skips the hash")
    proc = subprocess.run([sys.executable, "-m", "deepity", "inspect", path], capture_output=True, text=True,
                          env={**os.environ, "OMP_WAIT_POLICY": "PASSIVE", "GOMP_SPINCOUNT": "0"})
    check(proc.returncode == 0 and "layers.0.weight" in proc.stdout, "python -m deepity works")

    print("--- convert ---")
    index = os.path.join(tmp, "s.safetensors.index.json")
    check(run("convert", path, index, "--max-shard-size", "300")[0] == 0, "convert to a shard set")
    check(len([f for f in os.listdir(tmp) if f.startswith("s-")]) > 1, "the shard set has several files")
    same = lambda a, b: a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)
    check(same(dp.read_tensors(index), dp.read_tensors(path)), "the sharded copy holds identical tensors")
    merged = os.path.join(tmp, "merged.safetensors")
    check(run("convert", index, merged)[0] == 0 and same(dp.read_tensors(merged), dp.read_tensors(path)), "a shard set merges back")
    check(run("inspect", merged, "--json")[1].count('"origin"') == 1, "conversion keeps the metadata")
    check(run("convert", path, os.path.join(tmp, "p.safetensors"), "--max-shard-size", "1MB")[0] == 1, "a shard size without an index destination is an error")

    print("--- sizes ---")
    check(cli.parse_size("2GiB") == 2 << 30 and cli.parse_size("500MB") == 500 * 10**6 and cli.parse_size("1024") == 1024, "size strings parse")

print("PASSED" if not failures else f"FAILED: {failures} check(s)")
sys.exit(1 if failures else 0)
