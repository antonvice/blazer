"""Local text inference. Pass the backend an argv array, never a shell string."""
from std.ffi import external_call
from std.sys import argv, stderr
from local_models import apple_chip, mlx_command, readable


def usage():
    print("""Blazer 🔥  ·  Local inference on Apple Silicon

Usage
  ./blazer run "PROMPT" [options]     Print one answer
  ./blazer chat [options]             Interactive chat
  ./blazer serve [--port N] [options] Local OpenAI API on 127.0.0.1 (default 8080)
  ./blazer mlx [--fused|--mtp|--mtp-adaptive|--mtp-flash] "PROMPT" [N]  M4 Qwen3.5-4B MLX 4-bit
  --mtp            Draft with the BF16 MTP head and verify two tokens together
  --mtp-adaptive   With mlx, adaptive speculation and 66,560 total tokens
  --mtp-flash      Adaptive MTP, shared Q4 tiles and fused attention past 16K
  ./blazer mlx --mtp-adaptive --stdin 32 < prompt.txt   Read one UTF-8 prompt
  ./blazer mirai [--packed|--fused|--reuse|--prefill] "PROMPT" [N]  Experimental M4 Qwen3.5-4B-S, 1024 total tokens
  ./blazer mirai --chat [N]          Keep the M4 model loaded. /reset clears history, /exit quits
  --prefill        Process the prompt layer by layer with packed Mojo GPU tiles
  --packed         Use low-memory Mojo GPU prefill with mirai
  --reuse          Share activations across eight packed projection rows
  --fused          Try fused decode and adaptive packed prefill on the M4

Options
  --model PATH     Local GGUF file or MLX-LM directory (default Qwen3.5-4B GGUF)
  --model mlx2     Pinned 2-bit Qwen3.5-4B, native for short runs on M4
  --model mlx4     Pinned 4-bit Qwen3.5-4B, native for supported runs on M4
  --explain        Print the selected backend without loading the model
  --model moe      Qwen3.5-35B-A3B Q3_K_M (python3 engine/fetch.py --moe)
  --cpu-moe        Keep routed experts on CPU while using Metal for other layers
  --device NAME    metal (default) or cpu
  --context N      Context window in tokens (default 4096)
  --tokens N       Output limit for run or chat (default 256)
  --fresh          Skip context checkpoints for independent run or serve requests
  --draft          Mojo lookup for edits and extraction
  --stock-lookup   Built-in llama.cpp lookup for edits and extraction
  --mojo-ffn       Experimental M4 feed-forward kernel for the default 4B GGUF
  --mojo-qkv       Experimental M4 recurrent Q5_K projection (plain or --mtp-smart)
  --mtp            Use a trained multi-token prediction head
  --mtp-compact    Experimental 4B M4 draft shortlist (--mtp-tokens 1 to 3)
  --mtp-adaptive   With GGUF, use compact MTP with a variable depth (default cap 3)
  --mtp-cost       Experimental compact MTP using timing and confidence (cap 3)
  --mtp-smart      Adaptive draft vocabulary and MTP shutdown for fresh 4B requests
  --mtp-model FILE Use this separate MTP GGUF instead of an embedded head
  --mtp-tokens N   Maximum draft tokens per pass (default 1, enables MTP)""")


def launch(var command: List[String], build: String = "./engine/build.sh --native") raises:
    # execv takes NUL-terminated strings. Finish all list growth before
    # borrowing pointers, including when arguments fit in inline storage.
    var pointers = List[UInt]()
    for i in range(len(command)):
        command[i] += "\0"
        pointers.append(UInt(command[i].unsafe_ptr()))
    pointers.append(0)
    var executable = pointers[0]
    _ = external_call["execv", Int32](executable, pointers.unsafe_ptr())
    raise Error("Cannot start ", command[0][byte=0:-1], ". Rebuild with ", build)


def run() raises:
    var args = argv()
    if len(args) < 3 or args[2] == "--help" or args[2] == "-h":
        usage()
        return
    var root = args[1]
    var mode = args[2]
    if mode == "mlx":
        var fused = len(args) > 3 and args[3] == "--fused"
        var mtp = len(args) > 3 and args[3] == "--mtp"
        var flash = len(args) > 3 and args[3] == "--mtp-flash"
        var adaptive = flash or (len(args) > 3 and args[3] == "--mtp-adaptive")
        var i = 4 if fused or mtp or adaptive else 3
        if len(args) <= i or len(args) > i + 2 or not args[i]:
            raise Error('Usage: ./blazer mlx [--fused|--mtp|--mtp-adaptive|--mtp-flash] "PROMPT" [N]')
        var limit = Int(args[i + 1]) if len(args) == i + 2 else 32
        var context = 66560 if adaptive else 1024
        if limit < 1 or limit >= context:
            raise Error("Expected 1 to " + String(context - 1) + " generated tokens")
        if args[i] == "--stdin" and not adaptive:
            raise Error("Use ./blazer mlx --mtp-adaptive or --mtp-flash with --stdin [N]")
        var weights = root + "/.cache/bench001/mlx4\0"
        if external_call["setenv", Int32](String("LAB_MLX\0").unsafe_ptr(), weights.unsafe_ptr(), Int32(1)) != 0:
            raise Error("Cannot set the MLX checkpoint path")
        var target = String("affine-decode") if fused else String("affine-tile")
        if mtp:
            target = String("affine-mtp")
        if adaptive:
            target = String("affine-flash") if flash else String("affine-long")
        if flash:
            if external_call["setenv", Int32](String("LAB_PANEL\0").unsafe_ptr(), String("1\0").unsafe_ptr(), Int32(1)) != 0:
                raise Error("Cannot enable shared 4-bit projections")
        if fused:
            for key in ["LAB_AFFINE_FAST", "LAB_AFFINE_OVERLAP"]:
                if external_call["setenv", Int32]((key + "\0").unsafe_ptr(), String("1\0").unsafe_ptr(), Int32(1)) != 0:
                    raise Error("Cannot enable fused decode")
        var build = "bash research/" + target + "/build.sh"
        var worker: List[String] = [root + "/.cache/" + target + "/worker", root, args[i], String(limit)]
        launch(worker^, build)
        return
    if mode == "mirai":
        var chat = len(args) > 3 and args[3] == "--chat"
        var packed = len(args) > 3 and (
            args[3] == "--packed" or args[3] == "--fused" or args[3] == "--reuse" or args[3] == "--prefill"
        )
        var i = 4 if packed else 3
        if len(args) <= i or len(args) > i + 2 or not args[i]:
            raise Error('Usage: ./blazer mirai [--packed|--fused|--reuse|--prefill] "PROMPT" [N]')
        var cap = Int(args[i + 1]) if len(args) == i + 2 else 32
        if cap < 1 or cap >= 1024:
            raise Error("Expected 1 to 1023 generated tokens")
        var worker: List[String] = [root + "/.cache/uzu/qwen-s", root, args[i], String(cap)]
        if packed or chat:
            worker.append(args[3])
        launch(worker^, "bash experiments/build_trellis.sh")
        return
    var serve = mode == "serve"
    if not serve and mode != "run" and mode != "chat":
        raise Error("Expected run, chat, serve, mlx or mirai. See ./blazer --help")
    var default_model = root + "/.cache/models/Qwen3.5-4B-Q4_K_M.gguf"
    var model = default_model
    var explain = False
    var context_given = False
    var device = String("metal")
    var cpu_moe = False
    var context = 4096
    var tokens = 256
    var port = 8080
    var lookup = String()
    var mtp = False
    var fresh = False
    var compact = False
    var adaptive = False
    var cost = False
    var smart = False
    var width_given = False
    var mojo_ffn = False
    var mojo_qkv = False
    var head = String()
    var width = 1
    var prompt = String()
    var i = 3
    while i < len(args):
        var flag = args[i]
        i += 1
        if flag == "--help" or flag == "-h":
            usage()
            return
        if flag == "--explain":
            explain = True
            continue
        if flag == "--cpu-moe":
            cpu_moe = True
            continue
        if flag == "--mtp":
            mtp = True
            continue
        if flag == "--fresh":
            fresh = True
            continue
        if flag == "--mtp-smart":
            mtp = True
            compact = True
            smart = True
            fresh = True
            continue
        if flag == "--mtp-compact" or flag == "--mtp-adaptive" or flag == "--mtp-cost":
            mtp = True
            compact = True
            if flag == "--mtp-adaptive":
                adaptive = True
            if flag == "--mtp-cost":
                cost = True
            continue
        if flag == "--mojo-ffn":
            mojo_ffn = True
            continue
        if flag == "--mojo-qkv":
            mojo_qkv = True
            continue
        if flag == "--draft" or flag == "--stock-lookup":
            if lookup and lookup != flag:
                raise Error("Choose one of --draft and --stock-lookup")
            lookup = flag
            continue
        if flag == "--" and mode == "run" and not prompt and i + 1 == len(args):
            prompt = args[i]
            break
        if mode == "run" and not flag.startswith("-") and not prompt:
            prompt = flag
            continue
        if i == len(args):
            raise Error("Unknown option or missing value for ", flag)
        var value = args[i]
        i += 1
        if flag == "--model":
            model = value
        elif flag == "--mtp-model":
            if not value:
                raise Error("Expected a separate MTP file")
            head = value
            mtp = True
        elif flag == "--mtp-tokens":
            width = Int(value)
            width_given = True
            mtp = True
        elif flag == "--device":
            device = value
        elif flag == "--context":
            context_given = True
            context = Int(value)
        elif flag == "--tokens" and not serve:
            tokens = Int(value)
        elif flag == "--port" and serve:
            port = Int(value)
        else:
            raise Error("Unexpected argument ", flag, ". See ./blazer --help")

    if mode == "run" and not explain and not prompt.strip():
        raise Error("Expected one quoted prompt. See ./blazer --help")
    if context < 1 or tokens < 1 or port < 1 or port > 65535:
        raise Error("Use positive token counts and a port in 1..65535")
    if device != "cpu" and device != "metal":
        raise Error("Expected --device cpu or --device metal")
    if not model:
        raise Error("Expected a local model path")
    if model == "mlx2" or model == "mlx4" or readable(model + "/."):
        if cpu_moe or device != "metal" or context_given or fresh or lookup or mtp or mojo_ffn or mojo_qkv:
            raise Error("MLX manages context and device. GGUF overrides do not apply to MLX models")
        var mlx = mlx_command(root, mode, model, prompt, tokens, port)
        if explain:
            print("MLX", model, "on", apple_chip(), "via", mlx[0])
        else:
            launch(mlx^, "see the MLX setup in README.md")
        return
    if cpu_moe and (device != "metal" or model == default_model):
        raise Error("--cpu-moe needs --device metal and --model moe or a local MoE GGUF")
    var moe_model = root + "/.cache/models/Qwen3.5-35B-A3B-Q3_K_M.gguf"
    if model == "moe" or model == moe_model:
        model = moe_model
        if mtp:
            raise Error("The pinned MoE has no embedded MTP head. Omit MTP flags")
        if external_call["access", Int32]((model + "\0").unsafe_ptr(), Int32(4)) != 0:
            raise Error("Fetch the MoE checkpoint with python3 engine/fetch.py --moe")
    if mtp and lookup:
        raise Error("Choose one draft method. MTP and prompt lookup cannot be combined")
    if adaptive and cost:
        raise Error("Choose one draft policy, --mtp-adaptive or --mtp-cost")
    if smart and (adaptive or cost or mode == "chat" or (width_given and width != 3)):
        raise Error("--mtp-smart uses three drafts for fresh run or serve requests and cannot combine policies")
    if (adaptive or cost or smart) and not width_given:
        width = 3
    if mtp and (width < 1 or width >= context):
        raise Error("MTP width must be positive and smaller than the context")
    if fresh and mode == "chat":
        raise Error("--fresh is for independent run or serve requests")
    var qkv_path = root + "/.cache/step/metal"
    if mojo_qkv:
        if device != "metal" or model != default_model or lookup or mojo_ffn or (mtp and not smart):
            raise Error("--mojo-qkv requires the default 4B on Metal with ordinary decode or --mtp-smart")
        for file in ["libggml-metal.1.dylib", "qkv2.metallib"]:
            if external_call["access", Int32]((qkv_path + "/" + file + "\0").unsafe_ptr(), Int32(4)) != 0:
                raise Error("Missing ", file, ". Build with node experiments/build_step.mjs .cache/step/metal")
        # Select only the two-row recurrent input projection tested on 512 tokens.
        if external_call["setenv", Int32](String("LAB_SOLO\0").unsafe_ptr(),
                                          String("0002000\0").unsafe_ptr(), Int32(1)) != 0:
            raise Error("Could not select the Mojo Q5_K projection")
        if not compact:
            if external_call["setenv", Int32](String("DYLD_LIBRARY_PATH\0").unsafe_ptr(),
                                              (qkv_path + "\0").unsafe_ptr(), Int32(1)) != 0:
                raise Error("Could not select the experimental Metal library")
    if compact:
        if model != default_model or device != "metal" or width > 3 or head or mojo_ffn:
            raise Error("--mtp-compact requires the default 4B on Metal, 1 to 3 draft tokens and no other experimental overlay or head")
        head = root + "/.cache/models/Qwen3.5-4B-MTP-Q4_K_M.gguf"
        var overlay = root + "/.cache/traffic/kv"
        if external_call["access", Int32]((overlay + "/libllama.1.dylib\0").unsafe_ptr(), Int32(4)) != 0:
            raise Error("Build the overlay with node experiments/build_shortlist.mjs .cache/traffic/kv catchup")
        if mojo_qkv:
            overlay += ":" + qkv_path
        if smart:
            var server = root + "/.cache/polyglot/smart"
            if external_call["access", Int32]((server + "/libllama-server-impl.dylib\0").unsafe_ptr(), Int32(4)) != 0:
                raise Error("Build the server with node experiments/build_smart.mjs .cache/polyglot/smart")
            overlay = server + ":" + overlay
            for key in ["LAB_SMART", "LAB_EARLY", "LAB_SINGLE_TURN"]:
                if serve and key == "LAB_SINGLE_TURN":
                    _ = external_call["unsetenv", Int32]((key + "\0").unsafe_ptr())
                elif external_call["setenv", Int32]((key + "\0").unsafe_ptr(), String("1\0").unsafe_ptr(), Int32(1)) != 0:
                    raise Error("Could not set ", key)
        if adaptive or cost:
            var policy = root + ("/.cache/sustained/policy" if cost else "/.cache/adaptive/policy")
            if external_call["access", Int32]((policy + "/libllama-common.1.dylib\0").unsafe_ptr(), Int32(4)) != 0:
                if cost:
                    raise Error("Build the policy with node experiments/build_cost.mjs .cache/sustained/policy")
                raise Error("Build the policy with node experiments/build_adaptive.mjs .cache/adaptive/policy")
            overlay = policy + ":" + overlay
            var switch = String("LAB_COST\0") if cost else String("LAB_ADAPTIVE\0")
            if external_call["setenv", Int32](switch.unsafe_ptr(), String("1\0").unsafe_ptr(), Int32(1)) != 0:
                raise Error("Could not enable the MTP policy")
        for key, value in [("DYLD_LIBRARY_PATH", overlay), ("LLAMA_MTP_DRAFT_VOCAB", String("65536")),
                           ("LLAMA_MTP_DRAFT_FALLBACK", String("1"))]:
            if external_call["setenv", Int32]((key + "\0").unsafe_ptr(), (value + "\0").unsafe_ptr(), Int32(1)) != 0:
                raise Error("Could not set ", key)
    if mojo_ffn:
        if device != "metal" or model != default_model or lookup or width != 1:
            raise Error("--mojo-ffn requires the default 4B model on Metal, with ordinary decode or one-token MTP")
        var variant = "pair" if mtp else "single"
        var path = root + "/.cache/inline/" + variant
        for file in ["libggml-metal.1.dylib", "verify.metallib"]:
            if external_call["access", Int32]((path + "/" + file + "\0").unsafe_ptr(), Int32(4)) != 0:
                raise Error("Missing ", file, ". Build the ", variant, " overlay as described in results/inline/REPRODUCE.md")
        # Scope the experimental backend to the child CLI or server only.
        if external_call["setenv", Int32](String("DYLD_LIBRARY_PATH\0").unsafe_ptr(),
                                          (path + "\0").unsafe_ptr(), Int32(1)) != 0:
            raise Error("Could not select the experimental Metal library")
    var binary = root + "/.cache/native/build/bin/llama-"
    binary += "server" if serve else "cli"
    var command: List[String] = [
        binary, "-m", model, "--offline", "-t", "4", "-tb", "4", "-np", "1",
        "-c", String(context), "-fa", "on", "--reasoning", "off", "--temp", "0",
        "--no-warmup",
    ]
    if device == "cpu":
        command.extend(["-dev", "none", "-ngl", "0", "--no-op-offload", "--no-kv-offload"])
    else:
        command.extend(["-dev", "MTL0", "-ngl", "999"])
        if cpu_moe:
            command.append("--cpu-moe")
    if mtp:
        if not head and model == default_model:
            head = root + "/.cache/models/Qwen3.5-4B-MTP-BF16.gguf"
        command.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", String(width)])
        if head:
            if external_call["access", Int32]((head + "\0").unsafe_ptr(), Int32(4)) != 0:
                raise Error("Missing MTP head ", head, ". Pass --mtp-model FILE or use a GGUF with an embedded head")
            command.extend(["--spec-draft-model", head])
    elif lookup:
        # The old lookup remains available to the paired benchmark.
        _ = external_call["unsetenv", Int32](String("LAB_MOJO_DRAFT\0").unsafe_ptr())
        var key = String("LAB_BOUNDED\0")
        var status: Int32
        if lookup == "--draft":
            status = external_call["setenv", Int32](key.unsafe_ptr(), String("1\0").unsafe_ptr(), Int32(1))
        else:
            status = external_call["unsetenv", Int32](key.unsafe_ptr())
        if status != 0:
            raise Error("Could not set draft mode")
        command.extend(["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "3",
                        "--spec-ngram-simple-size-m", "16"])
    if fresh:
        command.extend(["--ctx-checkpoints", "0"])
    if smart:
        command.extend(["-ub", "1024"])
    if serve:
        command.extend(["--host", "127.0.0.1", "--port", String(port)])
        command.append("--no-cache-prompt" if fresh else "--cache-prompt")
    else:
        command.extend(["-n", String(tokens)])
        if mode == "run":
            command.extend(["--single-turn", "--simple-io", "--color", "off",
                            "--no-escape", "-p", prompt])
    if not readable(model):
        raise Error("Cannot read local model ", model)
    if explain:
        print("GGUF", model, "on", device, "via", binary, "context", context)
        return
    launch(command^)


def main():
    try:
        run()
    except e:
        print("qwen:", e, file=stderr)
        _ = external_call["exit", Int32](Int32(2))
