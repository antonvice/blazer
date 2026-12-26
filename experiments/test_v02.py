"""Tiny split GGUFs and fake workers only. No model downloads or inference."""
import hashlib
import json
import os
import pty
import re
import select
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import mac_sessions

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("QWEN_CLI", ROOT / ".cache/native/blazer")).resolve()


def shard(index):
    def text(s):
        return struct.pack("<Q", len(s)) + s.encode()

    fields = [("split.count", 2, "<H", 2), ("split.no", 2, "<H", index)]
    if index == 0:
        fields += [("general.architecture", 8, "", "qwen4exp"),
                   ("qwen4exp.block_count", 4, "<I", 40),
                   ("qwen4exp.embedding_length", 4, "<I", 32),
                   ("qwen4exp.attention.head_count", 4, "<I", 16)]
    data = struct.pack("<4sIQQ", b"GGUF", 3, 1, len(fields))
    for key, tag, fmt, value in fields:
        data += text(key) + struct.pack("<I", tag) + (struct.pack(fmt, value) if fmt else text(value))
    data += text(f"blk.{index}.attn_q.weight") + struct.pack("<IQIQ", 1, 32, 0, 0)
    return data + bytes(-len(data) % 32 + 128)


class Release(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        d = self.root / ".cache"
        (d / "q4moe").mkdir(parents=True)
        (self.root / "engine").mkdir()
        for name in ("engine/fetch.py", "blazer"):
            shutil.copy(ROOT / name, self.root / name)
        pins = json.loads((ROOT / "engine/models.json").read_text())
        entry = next(r for r in pins["repositories"] if "Qwen4-35B" in r["repo"])
        actual = {name: digest for digest, name in (s.split() for s in
                  (ROOT / "research/qwen4-ssd/weights.sha256").read_text().splitlines())}
        self.assertEqual(entry["files"], actual)
        self.assertTrue(entry["opt_in"])
        self.files = []
        for i, name in enumerate(entry["files"]):
            blob = shard(i)
            (d / "q4moe" / name).write_bytes(blob)
            self.files.append(d / "models" / name)
            entry["files"][name] = hashlib.sha256(blob).hexdigest()
        (self.root / "engine/models.json").write_text(json.dumps(pins))
        self.fetch = [self.root / "blazer", "fetch", "qwen4-35b"]

    def cli(self, *args, ok=True):
        result = subprocess.run([BIN, self.root, *args], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0 if ok else 2, result.stdout + result.stderr)
        return result.stdout if ok else result.stderr

    def test_fetch_plan(self):
        self.assertIn("Both Qwen4 shards", self.cli("chat", "qwen4-35b", "--explain", ok=False))
        subprocess.run(self.fetch, check=True, capture_output=True)
        plan = self.cli("run", "qwen4-35b", "secret prompt", "--explain")
        for term in ("qwen4exp", "f32", "Unmeasured", "3840"):
            self.assertIn(term, plan)
        self.assertNotIn("secret prompt", plan)
        self.assertNotIn("\033", plan)
        self.assertIn("Short by", self.cli("chat", "qwen4-35b", "--device", "cpu", "--memory-mib", "2", "--explain", ok=False))
        self.files[1].write_bytes(shard(1)[:-1])
        self.assertIn("Cannot inspect", self.cli("serve", "qwen4-35b", "--explain", ok=False))

    def test_corrupt(self):
        (self.root / ".cache/q4moe" / self.files[1].name).write_bytes(b"bad")
        result = subprocess.run(self.fetch, capture_output=True)
        self.assertIn(b"SHA-256 mismatch", result.stderr)
        self.assertFalse(self.files[1].exists())

    def test_sessions(self):
        def reply(port, messages, cache_prompt=True):
            rate = int(re.search(r"\* (\d+)", messages[0]["content"])[1])
            cents = int(re.search(r"\((\d+)\)", messages[-1]["content"])[1])
            return {"choices": [{"message": {"content": str(rate * cents // 100)}}],
                    "usage": {"prompt_tokens_details": {"cached_tokens": int(cache_prompt)}}}

        with patch.object(mac_sessions, "chat_reply", side_effect=reply) as server:
            sessions = mac_sessions.coding_sessions(0)
        self.assertEqual(server.call_count, 120)
        self.assertEqual(len(sessions), 10)
        self.assertTrue(all(s["edited_correct"] and len(s["turns"]) == 5 and
                            all(t["correct"] for t in s["turns"]) for s in sessions))

    def test_worker(self):
        subprocess.run(self.fetch, check=True, capture_output=True)
        worker = self.root / ".cache/native/build/bin/llama-cli"
        worker.parent.mkdir(parents=True)
        worker.write_text('#!/bin/sh\nprintf "%s\\n" "$BLAZER_STATS" "$BLAZER_UI" "$BLAZER_CONTEXT" "$@"\n')
        worker.chmod(0o755)
        text = self.cli("run", "qwen4-35b", "two words", "--plain", "--stats")
        self.assertTrue(text.startswith("1\nplain\n4096\n"))
        self.assertTrue(text.endswith("two words\n"))
        self.cli("run", "--tokens", "4096", "--explain", ok=False)
        self.cli("chat", "qwen4-35b", "--model", "moe", ok=False)

    def test_color(self):
        for plain in (False, True):
            env = {**os.environ, "TERM": "xterm-256color"}
            env.pop("NO_COLOR", None)
            if plain:
                env["NO_COLOR"] = "1"
            master, slave = pty.openpty()
            try:
                proc = subprocess.Popen([BIN, self.root, "--help"], env=env, stdout=slave)
                try:
                    output = b""
                    while select.select([master], [], [], .2)[0] and len(output) < 8192:
                        output += os.read(master, 4096)
                    self.assertEqual(proc.wait(timeout=3), 0)
                    self.assertIn(b"Blazer", output)
                    self.assertEqual(b"\033[" in output, not plain)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
            finally:
                os.close(master)
                os.close(slave)


if __name__ == "__main__":
    unittest.main()
