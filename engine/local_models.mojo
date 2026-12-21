"""Local text model dispatch. Only the laboratory aliases select custom kernels."""
from std.ffi import external_call


def readable(path: String) -> Bool:
    return external_call["access", Int32]((path + "\0").unsafe_ptr(), Int32(4)) == 0


def apple_chip() -> String:
    var buf = List[UInt8](length=128, fill=0)
    var size = UInt(128)
    if external_call["sysctlbyname", Int32](
        String("machdep.cpu.brand_string\0").unsafe_ptr(), buf.unsafe_ptr(),
        Pointer(to=size), UInt(0), UInt(0)
    ) != 0:
        return "unknown"
    return String(unsafe_from_utf8_ptr=buf.unsafe_ptr())


def set_option(name: String, value: String) raises:
    if external_call["setenv", Int32]((name + "\0").unsafe_ptr(), (value + "\0").unsafe_ptr(), Int32(1)) != 0:
        raise Error("Cannot set ", name)


def mlx_command(root: String, mode: String, model: String, prompt: String,
                tokens: Int, port: Int) raises -> List[String]:
    var alias = model == "mlx4" or model == "mlx2"
    var path = root + "/.cache/bench001/" + model if alias else model
    if not readable(path + "/config.json"):
        raise Error("Expected a local MLX-LM directory with config.json at ", path)
    var chip = apple_chip()
    var four = model == "mlx4"
    var worker = root + "/.cache/" + ("affine-flash" if four else "affine-tile") + "/worker"
    var budget = 66560 if four else 1024
    # A UTF-8 byte upper bound leaves space for the pinned chat template.
    var fits = prompt.byte_length() + 32 + tokens <= budget
    if (alias and mode == "run" and chip == "Apple M4" and readable(worker) and fits
        and readable(path + "/model.safetensors")
        and readable(root + "/.cache/models/Qwen3.5-4B-Q4_K_M.gguf")
        and (not four or readable(root + "/.cache/models/Qwen3.5-4B-MTP-BF16.gguf"))):
        set_option("LAB_MLX", path)
        if four:
            set_option("LAB_PANEL", "1")
        return [worker, root, prompt, String(tokens)]

    # Let the installed MLX-LM load its own tokenizer, shards and quantization.
    var entry = "generate" if mode == "run" else "server" if mode == "serve" else "chat"
    var exe = root + "/.cache/bench001/lm/bin/mlx_lm." + entry
    if not readable(exe):
        raise Error("MLX-LM missing. Install mlx-lm into .cache/bench001/lm")
    set_option("HF_HUB_OFFLINE", "1")
    set_option("TRANSFORMERS_OFFLINE", "1")
    var cmd: List[String] = [exe, "--model=" + path, "--temp", "0"]
    if mode == "serve":
        cmd.extend(["--host", "127.0.0.1", "--port", String(port),
                    "--allowed-origins", "http://127.0.0.1:" + String(port)])
    else:
        cmd.extend(["--max-tokens", String(tokens)])
    if mode == "run":
        cmd.extend(["--prompt=" + prompt, "--verbose", "false",
                    "--chat-template-config", '{"enable_thinking":false}'])
    return cmd^
