"""Exercise GGUF selection on the published Gemma 4 file layout and Qwen projector collisions."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
import launch


class ModelFilesTest(unittest.TestCase):
    def test_thinker_pin(self):
        with tempfile.TemporaryDirectory() as cache, patch.object(launch, "CACHE", Path(cache)):
            model = Path(cache) / "models/Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS.gguf"
            model.parent.mkdir()
            model.touch()
            self.assertEqual(launch.resolve("aimlapi/Muse-Glimmer-1.5-30B-Uncensored-GGUF", None), model)

    def test_qwen_moe_pin(self):
        with tempfile.TemporaryDirectory() as cache, patch.object(launch, "CACHE", Path(cache)):
            model = Path(cache) / "models/Qwen3.5-35B-A3B-Q3_K_M.gguf"
            model.parent.mkdir()
            model.touch()
            self.assertEqual(launch.resolve("Qwen/Qwen3.5-35B-A3B", None), model)
            self.assertEqual(launch.resolve("unsloth/Qwen3.5-35B-A3B-GGUF", None), model)

    def test_invalid_qwen_moe_routing(self):
        for counts in [{}, {"experts": 256, "per_token": 0}, {"experts": 4, "per_token": 8}]:
            meta = {"causal": True, "architecture": "qwen35moe", "moe": counts}
            with self.subTest(counts=counts), patch.object(launch, "inspect", return_value=meta):
                with self.assertRaisesRegex(ValueError, "expert counts"):
                    launch.plan(None, Path("local.gguf"))

    def test_gemma_main_weights(self):
        for size in ("E2B", "E4B"):
            stem = f"gemma-4-{size}-it-"
            names = [
                prefix + stem + quant + ".gguf"
                for prefix in ("", "mmproj-", "mtp-")
                for quant in ("BF16", "Q4_0", "Q8_0")
            ]
            self.assertEqual(launch.preferred_gguf(names), stem + "Q4_0.gguf")

    def test_draft_files_and_ambiguous_targets(self):
        drafts = ["MTP/drafter-Q4_K_M.gguf", "mtp-small-Q4_0.gguf", "mmproj-F16.gguf"]
        self.assertIsNone(launch.preferred_gguf(drafts))
        integrated = "Qwen-integrated-MTP-Q4_K_M-00001-of-00002.gguf"
        self.assertEqual(
            launch.preferred_gguf(
                [integrated, integrated.replace("00001", "00002"), *drafts]
            ),
            integrated,
        )
        self.assertIsNone(
            launch.preferred_gguf(["a-Q4_K_M.gguf", "b-Q4_K_M.gguf", "c-Q4_0.gguf"])
        )

    def test_projector_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache"
            models = cache / "models"
            models.mkdir(parents=True)
            (root / "engine").mkdir()
            repos = []
            for alias in ("small", "large"):
                weight = alias + "-Q4_K_M.gguf"
                remote = "mmproj-F16.gguf"
                local = remote if alias == "small" else "large-" + remote
                files = {}
                for name, filename in [(weight, weight), (remote, local)]:
                    payload = (alias + name).encode()
                    (models / filename).write_bytes(payload)
                    files[name] = hashlib.sha256(payload).hexdigest()
                repos.append(
                    {
                        "base": "base/" + alias,
                        "repo": "vendor/" + alias,
                        "revision": "pinned",
                        "files": files,
                        "local_names": {remote: local},
                    }
                )
            (root / "engine/models.json").write_text(
                json.dumps({"repositories": repos})
            )
            with (
                patch.object(launch, "ROOT", root),
                patch.object(launch, "CACHE", cache),
            ):
                for repo in repos:
                    with self.subTest(model=repo["base"]):
                        weight = launch.resolve(repo["base"], None)
                        self.assertEqual(
                            launch.matching_projector(weight),
                            models / repo["local_names"]["mmproj-F16.gguf"],
                        )
                (models / "large-mmproj-F16.gguf").write_bytes(
                    (models / "mmproj-F16.gguf").read_bytes()
                )
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    launch.matching_projector(models / "large-Q4_K_M.gguf")


if __name__ == "__main__":
    unittest.main()
