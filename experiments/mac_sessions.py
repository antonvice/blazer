"""Test the normal loopback launcher on multi-turn, overlapping, cancelled and boundary requests."""

import argparse
import base64
import concurrent.futures
import contextlib
import http.client
import json
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from research import ROOT, save

OUT = ROOT / "results/mac-release"
QUESTION = "Which codeword did I give you? Return only that word."


@contextlib.contextmanager
def server(
    work,
    device,
    vision=False,
    context=None,
    model=None,
    tokens=None,
    cache_prompt=False,
    prompt_lookup=False,
):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = [
        sys.executable,
        ROOT / "engine/launch.py",
        "--serve",
        "--device",
        device,
        "--mtp",
        "off",
        "--context",
        str(context or (2048 if vision else 1024)),
        "--attention",
        "on",
        "--port",
        str(port),
    ]
    if model is not None:
        args.append(model)
    if cache_prompt:
        args.append("--cache-prompt")
    if prompt_lookup:
        args.append("--prompt-lookup")
    if context is not None:
        tokens = 32 if tokens is None else tokens
        args += ["--input-tokens", str(context - tokens)]
    if tokens is not None:
        args += ["--tokens", str(tokens)]
    if device == "cpu":
        args.append("--weight-cache")
    if vision:
        args += ["--mmproj", "auto"]
    with (work / f"{device}-{vision}.log").open("w+") as log:
        proc = subprocess.Popen(args, stdout=log, stderr=log)
        try:
            for _ in range(900):
                if proc.poll() is not None:
                    raise RuntimeError("server exited during startup")
                try:
                    with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/health", timeout=1
                    ) as r:
                        if json.load(r)["status"] == "ok":
                            break
                except OSError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("startup timed out")
            yield port
        except Exception as error:
            error.add_note(
                (work / f"{device}-{vision}.log").read_text(errors="replace")[-2400:]
            )
            raise
        finally:
            proc.terminate()
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def post(port, path, body):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        conn.request(
            "POST", path, json.dumps(body), {"Content-Type": "application/json"}
        )
        resp = conn.getresponse()
        return resp.status, json.load(resp)
    finally:
        conn.close()


def chat_reply(port, messages, **options):
    status, r = post(
        port,
        "/v1/chat/completions",
        {
            "messages": messages,
            "temperature": 0,
            "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False},
            **options,
        },
    )
    if status != 200:
        raise ValueError(r)
    return r


def send_chat(port, messages):
    return chat_reply(port, messages)["choices"][0]["message"]["content"].strip()


def history(word, answer):
    return [
        {"role": "user", "content": f"My codeword is {word}. Acknowledge with OK."},
        {"role": "assistant", "content": answer},
        {"role": "user", "content": QUESTION},
    ]


def run(device, work, model=None, output=OUT, vision=True, cache_prompt=False):
    row = {"device": device}
    with server(work, device, model=model, cache_prompt=cache_prompt) as port:
        histories = []
        expected = []
        for word in ["MANGO", "TULIP"]:
            first = [
                {
                    "role": "user",
                    "content": f"My codeword is {word}. Acknowledge with OK.",
                }
            ]
            h = history(word, send_chat(port, first))
            response = chat_reply(port, h)
            answer = response["choices"][0]["message"]["content"].strip()
            if cache_prompt:
                reused = response["usage"]["prompt_tokens_details"]["cached_tokens"]
                fresh = chat_reply(port, h, cache_prompt=False)
                assert (
                    reused > 0
                    and fresh["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
                )
                assert fresh["choices"][0]["message"]["content"].strip() == answer
                row.setdefault("followup_tokens_reused", {})[word] = reused
            if word not in answer.upper():
                raise ValueError((word, answer))
            expected.append(answer)
            histories.append(h)
        row["multi_turn"] = expected
        longer = [
            h[:-1]
            + [
                {
                    "role": "user",
                    "content": "Write my codeword 20 times, separated by spaces.",
                }
            ]
            for h in histories
        ]
        isolated = [send_chat(port, h) for h in longer]
        assert "MANGO" in isolated[0].upper() and "TULIP" in isolated[1].upper()
        assert "TULIP" not in isolated[0].upper() and "MANGO" not in isolated[1].upper()

        def second_client():
            sent = time.monotonic()
            answer = send_chat(port, longer[1])
            return answer, sent, time.monotonic()

        # Both live HTTP request intervals must overlap on the single serving slot.
        first_sent = time.monotonic()
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        c.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(
                {
                    "messages": longer[0],
                    "temperature": 0,
                    "max_tokens": 32,
                    "stream": True,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            ),
            {"Content-Type": "application/json"},
        )
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            other = pool.submit(second_client)
            response = c.getresponse()
            assert response.status == 200
            chunks = [
                line.decode().strip()[6:]
                for line in response
                if line.startswith(b"data: ")
            ]
            assert chunks[-1] == "[DONE]"
            first = "".join(
                json.loads(s)["choices"][0]["delta"].get("content", "") or ""
                for s in chunks[:-1]
                if json.loads(s).get("choices")
            ).strip()
            finished = time.monotonic()
            second, sent, done = other.result(120)
            assert [first, second] == isolated
            row["overlap_s"] = min(finished, done) - max(first_sent, sent)
            assert row["overlap_s"] > 0
        c.close()
        row["overlap"] = isolated
        log_path = work / f"{device}-False.log"
        before_cancel = log_path.stat().st_size
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        c.request(
            "POST",
            "/completion",
            json.dumps(
                {
                    "prompt": "Count upwards from one:",
                    "temperature": 0,
                    "n_predict": 600,
                    "ignore_eos": True,
                    "stream": True,
                }
            ),
            {"Content-Type": "application/json"},
        )
        stream = c.getresponse()
        for line in stream:
            if line.startswith(b"data: ") and json.loads(line[6:]).get("content"):
                break
        else:
            raise ValueError("no streamed token to cancel")
        stream.close()
        c.close()
        start = time.monotonic()
        assert send_chat(port, histories[1]) == expected[1]
        row["fresh_after_cancel_s"] = time.monotonic() - start
        with log_path.open("rb") as log:
            log.seek(before_cancel)
            lines = log.read().decode(errors="replace").splitlines()
        row["cancel_log"] = [
            line.strip() for line in lines if "cancel task, id_task" in line
        ]
        assert row["cancel_log"], (
            "the server did not acknowledge the stream cancellation"
        )
        _, encoded = post(
            port, "/tokenize", {"content": " paper", "add_special": False}
        )
        token = encoded["tokens"][0]
        row["boundary"] = {}
        for n in (1023, 1024, 1025):
            status, r = post(
                port,
                "/completion",
                {
                    "prompt": [token] * n,
                    "n_predict": 1,
                    "temperature": 0,
                    "cache_prompt": False,
                    "ignore_eos": True,
                },
            )
            if n == 1023:
                assert (
                    status == 200
                    and r["timings"]["prompt_n"] == n
                    and r["timings"]["predicted_n"] == 1
                ), r
            else:
                assert 400 <= status < 500 and "context" in str(r).lower(), r
            row["boundary"][n] = {
                "status": status,
                "detail": r.get("error", {}).get("message", "generated one token"),
            }
        assert send_chat(port, histories[0]) == expected[0]
    if not vision:
        return row
    with server(
        work, device, vision=True, model=model, cache_prompt=cache_prompt
    ) as port:
        row["documents"] = []
        for expected_id in ("7429", "1856"):
            im = Image.new("RGB", (700, 340), "white")
            draw = ImageDraw.Draw(im)
            font = "/System/Library/Fonts/Supplemental/Arial.ttf"
            draw.text(
                (38, 30),
                "SHIPPING RECEIPT",
                fill="black",
                font=ImageFont.truetype(font, 46),
            )
            draw.line((38, 106, 655, 106), fill="black", width=2)
            draw.text(
                (38, 140),
                "Order number: " + expected_id,
                fill="black",
                font=ImageFont.truetype(font, 45),
            )
            draw.text(
                (38, 235),
                "Quantity: 12",
                fill="black",
                font=ImageFont.truetype(font, 35),
            )
            fixture = output / f"receipt-{expected_id}.png"
            im.save(fixture)
            url = (
                "data:image/png;base64,"
                + base64.b64encode(fixture.read_bytes()).decode()
            )
            answer = send_chat(
                port,
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": url}},
                            {
                                "type": "text",
                                "text": "Read the order number on this receipt. Answer with the four digits only.",
                            },
                        ],
                    }
                ],
            )
            row["documents"].append(
                {
                    "expected": expected_id,
                    "actual": answer,
                    "correct": re.findall(r"\d+", answer) == [expected_id],
                }
            )
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="model argument for the public launcher")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--text-only", action="store_true")
    parser.add_argument("--cache-prompt", action="store_true")
    args = parser.parse_args()
    if (args.model or args.cache_prompt) and not args.output:
        parser.error("provide a separate --output directory for the selected model")
    output = args.output or OUT
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for device in ("cpu", "MTL0"):
            row = run(
                device,
                Path(tmp),
                args.model,
                output,
                not args.text_only,
                args.cache_prompt,
            )
            save(output / f"sessions-{device}.json", row)
