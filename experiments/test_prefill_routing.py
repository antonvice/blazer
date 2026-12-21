"""A normal latency table must never override a compact-prefill request."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import workload


class PrefillRoutingTest(unittest.TestCase):
    @patch.object(workload, "machine", return_value=["test M4"])
    def test_only_use_measurements_for_the_requested_policy(self, _host):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            server = root / "server"
            model = root / "model.gguf"
            server.write_bytes(b"server")
            model.write_bytes(b"model")
            args = SimpleNamespace(
                input_tokens=992,
                tokens=32,
                mtp="off",
                attention="on",
                threads=4,
                cache_prompt=False,
            )
            row = {
                "device": "MTL0",
                "shape": [1024, 992, 32],
                "seconds": 10,
                "ttft_s": 8,
                "decode_tps": 15,
                "sha256": workload.digest(model),
            }
            table = {
                "machine": ["test M4"],
                "threads": 4,
                "binaries": {"server": workload.digest(server)},
                "workloads": [row],
            }
            for name, measurement in [
                ("mac-release", table),
                (
                    "fresh-prefill",
                    dict(
                        table,
                        prompt_batch_size=128,
                        context_checkpoints=0,
                        workloads=[dict(row, peak_physical_mib=322)],
                    ),
                ),
            ]:
                folder = root / "results" / name
                folder.mkdir(parents=True)
                (folder / "dispatch.json").write_text(json.dumps(measurement))
            base = {"context": 1024, "model": str(model), "cpu_weight_cache": None}
            compact = dict(base, context_checkpoints=0, prompt_batch_size=128)

            def pick(plan):
                return workload.release_choice(plan, args, ["MTL0"], root, server)

            self.assertEqual(pick(base)["prompt_batch_size"], 512)
            self.assertEqual(
                pick(compact)["measured_by_device"]["MTL0"]["peak_physical_mib"], 322
            )
            self.assertIsNone(pick(dict(compact, prompt_batch_size=256)))
            args.cache_prompt = True
            self.assertIsNone(pick(compact))
            args.cache_prompt = False
            args.input_tokens = 991
            self.assertIsNone(pick(compact))
            args.input_tokens = 992
            server.write_bytes(b"different build")
            self.assertIsNone(pick(compact))

    def test_wide_kernel_requires_matching_measurements_and_the_measured_library(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            release = {"machine": ["M4"], "threads": 4, "binaries": {"server": "pin"}}
            shape = [4096, 4064, 32]

            def pick(s):
                return workload.measured_metal_prefill(root, release, "weight", s)

            self.assertIsNone(pick(shape))
            folder = root / ".cache/gdn-groups/metal-only"
            folder.mkdir(parents=True)
            lib = folder / "libggml-metal.1.2.0.dylib"
            lib.write_bytes(b"tested Metal library")
            for name in ("libggml-metal.dylib", "libggml-metal.1.dylib"):
                (folder / name).symlink_to(lib.name)
            path = root / "results/fresh-prefill/kernel-dispatch.json"
            path.parent.mkdir(parents=True)
            path.write_text(
                json.dumps(
                    dict(
                        release,
                        metal_sha256=workload.digest(lib),
                        model="weight",
                        workloads=[{"shape": shape, "simd_groups": 8}],
                    )
                )
            )
            self.assertEqual(pick(shape)["simd_groups"], 8)
            self.assertIsNone(pick([1024, 992, 32]))
            self.assertIsNone(
                workload.measured_metal_prefill(root, release, "other", shape)
            )
            self.assertIsNone(
                workload.measured_metal_prefill(
                    root, dict(release, threads=8), "weight", shape
                )
            )
            extra = folder / "libother.dylib"
            extra.touch()
            self.assertIsNone(pick(shape))
            extra.unlink()
            lib.write_bytes(b"different Metal library")
            self.assertIsNone(pick(shape))
