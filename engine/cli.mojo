"""Local text inference. Pass the backend an argv array, never a shell string."""
from std.ffi import external_call
from std.sys import argv, stderr
from local_models import host_chip, mlx_command, readable, set_option
from placement import Placement
from devices import Device, choose, devices


def title(text: String, color: Bool):
    var accent = String("\x1b[1;38;5;208m") if color else String()
    var reset = String("\x1b[0m") if color else String()
    print(accent + "Blazer" + reset + "   /   " + text)


def usage(all_flags: Bool = False):
    if not all_flags:
        title("0.2 dev   ·   " + host_chip(), external_call["blazer_terminal", Int32]() == 2)
        print("""
  Start here
    ./blazer fetch qwen3.5-4b       Download and verify the default model
    ./blazer chat                   Start a conversation
    ./blazer devices                Show available GPUs and the default
    ./blazer run "Explain tides"    Stream one answer
    ./blazer serve --port 8080      Local OpenAI-compatible API

  Larger models
    ./blazer fetch qwen4-35b        Heretic v3 · two GGUF shards · 36.24 GB
    ./blazer chat qwen4-35b         Plan memory and stream experts as needed
    ./blazer chat qwen4-35b --explain

  Options
    --model PATH     GGUF file, MLX directory or model alias
    --device NAME    auto, metal, cuda, rocm, cpu or an exact device ID
    --context N      Total window including the reply (4096)
    --tokens N       Maximum reply for run and chat (256)
    --auto           Fit GGUF weights and context to available memory
    --memory-mib N   Limit the estimated plan, including expert cache
    --explain        Preview without starting inference
    --stats          Write local performance counters to stderr
    --plain          Disable terminal styling
    --help-all       See expert, draft and experimental options""")
        return
    print("""Blazer 🔥  ·  Local inference   ·   Mojo

Usage
  ./blazer run "PROMPT" [options]     Print one answer
  ./blazer chat [options]             Interactive chat
  ./blazer quantize [--hardware] FLOAT.gguf IMATRIX.gguf CONTROL.gguf   Experimental GGUF export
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
  --model thinker  Muse Glimmer 1.5 30B IQ3_XXS, high reasoning (python3 engine/fetch.py --thinker)
  --model qwen4-35b  Qwen4 Heretic v3 UD-Q4_K_XL, automatic GGUF planning
  --model qwen3.5-4b  Default Qwen3.5-4B Q4_K_M
  --stats          Print local measurements on stderr (native GGUF)
  --plain          Disable terminal styling
  --model moe      Legacy Qwen3.5-35B-A3B benchmark only (optional)
  --cpu-moe        Keep routed experts on CPU while offloading other layers
  --n-cpu-moe N    Keep routed experts of the first N layers on CPU
  --moe-cache-mib N|auto   Metal cache for host experts (MiB, disabled by default)
  --moe-cache-cpu-share F  Fraction of cache misses computed on CPU (0..1)
  --ssd-experts    Stream uncached host experts from the GGUF on macOS
  --expert-stats   Log routed selections, reuse and cache hits per request
  --prefetch-experts N  Read ahead up to N uncached experts per layer (0..8)
  --cache-type-k TYPE      Attention key storage (f16, q8_0, q4_0, etc.)
  --cache-type-v TYPE      Attention value storage (default f16)
  --auto           Plan KV precision, expert placement and read-ahead for this Mac
  --expert-batch N  Stream 32, 128, 256, 512, 1024 or 2048 tokens per prompt batch
  --memory-mib N   Cap the auto planner’s memory estimate (implies --auto)
  --fit on|off     Fit GPU layers to memory or request full GPU offload
  --device NAME    auto (default), metal, cuda, rocm, cpu or an ID from ./blazer devices
  --context N      Context window in tokens (default 4096)
  --tokens N       Output limit for run or chat (default 256, thinker 2048)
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
    if mode == "devices":
        var gpus = devices()
        var picked = choose(gpus, "auto")
        title("Available devices", external_call["blazer_terminal", Int32]() == 2)
        print("  cpu   ", host_chip())
        for gpu in gpus:
            print(" ", gpu.id, " · ", gpu.name, " · ", gpu.free_mib, "/", gpu.total_mib, "MiB available")
        print("  Default       ", picked.kind, picked.id if picked.kind != "cpu" else "")
        return
    if mode == "--help-all":
        usage(True)
        return
    if mode == "--version":
        print("Blazer 0.2.0-dev")
        return
    if (mode == "mlx" or mode == "mirai") and not host_chip().startswith("Apple M"):
        raise Error("These specialized workers require Apple Silicon. Use run, chat or serve with a GGUF")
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
    var stats = False
    var plain = False
    var explicit_model = False
    var context_given = False
    var request = String("auto")
    var mem = Placement()
    var context = 4096
    var tokens = 256
    var tokens_given = False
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
        if flag == "--plain":
            plain = True
            continue
        if flag == "--stats":
            stats = True
            continue
        if flag == "--help-all":
            usage(True)
            return
        if i == 4 and flag in ["qwen4-35b", "qwen3.5-4b"] and (
            mode != "run" or (i < len(args) and (args[i] == "--explain" or not args[i].startswith("-")))
        ):
            model = flag
            explicit_model = True
            continue
        if flag == "--explain":
            explain = True
            continue
        if flag in ["--auto", "--cpu-moe", "--ssd-experts", "--expert-stats"]:
            if flag == "--auto":
                mem.auto_plan = True
            elif flag == "--cpu-moe":
                mem.cpu_moe = True
            elif flag == "--ssd-experts":
                mem.ssd = True
            else:
                mem.stats = True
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
            if explicit_model:
                raise Error("Choose one model")
            explicit_model = True
            model = value
        elif flag == "--memory-mib":
            mem.cap = Int(value)
            if mem.cap < 1:
                raise Error("Expected a positive memory budget in MiB")
            mem.auto_plan = True
        elif flag == "--fit":
            if value != "on" and value != "off":
                raise Error("Expected --fit on or off")
            mem.fit = value
        elif flag == "--n-cpu-moe":
            mem.cpu_layers = Int(value)
            if mem.cpu_layers < 1 or mem.cpu_layers > 65535:
                raise Error("Expected --n-cpu-moe in 1..65535")
        elif flag == "--expert-batch":
            mem.batch = Int(value)
            if mem.batch != 32 and mem.batch != 128 and mem.batch != 256 and mem.batch != 512 and mem.batch != 1024 and mem.batch != 2048:
                raise Error("Expected --expert-batch 32, 128, 256, 512, 1024 or 2048")
            mem.ssd = True
        elif flag == "--prefetch-experts":
            mem.prefetch = Int(value)
            if mem.prefetch < 0 or mem.prefetch > 8:
                raise Error("Expected --prefetch-experts in 0..8")
        elif flag == "--moe-cache-mib":
            if value != "auto" and (Int(value) < 0 or Int(value) > 2147483647):
                raise Error("Expected --moe-cache-mib auto or a nonnegative MiB count")
            mem.cache = value if value == "auto" else String(Int(value))
        elif flag == "--moe-cache-cpu-share":
            var fraction = Float64(value)
            if not (fraction >= 0 and fraction <= 1):
                raise Error("Expected a CPU share in 0..1")
            mem.share = value
        elif flag == "--cache-type-k" or flag == "--cache-type-v":
            if value not in ["f16", "bf16", "f32", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1", "iq4_nl", "f8_e4m3"]:
                raise Error("Unknown KV cache type ", value)
            if flag == "--cache-type-k":
                mem.key_type = value
            else:
                mem.value_type = value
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
            request = value
        elif flag == "--context":
            context_given = True
            context = Int(value)
        elif flag == "--tokens" and not serve:
            tokens = Int(value)
            tokens_given = True
        elif flag == "--port" and serve:
            port = Int(value)
        else:
            raise Error("Unexpected argument ", flag, ". See ./blazer --help")

    if mode == "run" and not explain and not prompt.strip():
        raise Error("Expected one quoted prompt. See ./blazer --help")
    if context < 1 or tokens < 1 or port < 1 or port > 65535:
        raise Error("Use positive token counts and a port in 1..65535")
    if not model:
        raise Error("Expected a local model path")
    if model == "qwen3.5-4b":
        model = default_model
    if model == "qwen4-35b":
        var prefix = root + "/.cache/models/Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-0000"
        model = prefix + "1-of-00002.gguf"
        if not readable(model) or not readable(prefix + "2-of-00002.gguf"):
            raise Error("Both Qwen4 shards are required. Use ./blazer fetch qwen4-35b")
        mem.auto_plan = True
    if model == "mlx2" or model == "mlx4" or readable(model + "/."):
        if not host_chip().startswith("Apple M"):
            raise Error("This MLX-LM path requires Apple Silicon. Use a GGUF for this host")
        if stats or plain:
            raise Error("The MLX worker controls its own display and timing")
        if mem.requested() or request not in ["auto", "metal"] or context_given or fresh or lookup or mtp or mojo_ffn or mojo_qkv:
            raise Error("MLX manages context and device. GGUF overrides do not apply to MLX models")
        var mlx = mlx_command(root, mode, model, prompt, tokens, port)
        if explain:
            print("MLX", model, "on", host_chip(), "via", mlx[0])
        else:
            launch(mlx^, "see the MLX setup in README.md")
        return
    var selected = choose(List[Device]() if request == "cpu" else devices(), request)
    var device = selected.kind
    var thinker_model = root + "/.cache/models/Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS.gguf"
    var thinker = model == "thinker" or model == thinker_model
    if thinker:
        if mem.experts() or mtp:
            raise Error("Muse is dense and has no Qwen draft head. Omit --cpu-moe and MTP flags")
        model = thinker_model
        if external_call["access", Int32]((model + "\0").unsafe_ptr(), Int32(4)) != 0:
            raise Error("Install Muse with python3 engine/fetch.py --thinker")
        if not tokens_given:
            tokens = 2048
    if not serve and tokens >= context:
        raise Error("Reserve at least one input token. Reduce --tokens or increase --context")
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
    # The local tuning panel covers standard 4K, single-slot GGUF serving.
    var tuned: Int32 = -1
    if (serve and device == "metal" and mem.auto_plan and model == default_model and context == 4096
        and not (mtp or lookup or mojo_qkv or mojo_ffn or mem.fit or mem.cap or mem.key_type or mem.value_type)):
        tuned = external_call["blazer_tuned_kernel", Int32]((root + "\0").unsafe_ptr(), (model + "\0").unsafe_ptr())
        mojo_qkv = tuned == 2
        mojo_ffn = tuned == 3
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
        "-c", String(context), "-fa", "on", "--temp", "0",
        "--no-warmup",
    ]
    if thinker:
        command.extend(["--reasoning-effort", "high"])
    else:
        command.extend(["--reasoning", "off"])
    if mtp and not head and model == default_model:
        head = root + "/.cache/models/Qwen3.5-4B-MTP-BF16.gguf"
    var terminal = Int(external_call["blazer_terminal", Int32]())
    if explain:
        title("Execution plan", terminal == 2 and not plain)
        print("  Hardware       ", host_chip(), " · ", device)
        if tuned >= 0:
            var kernel = "Mojo QKV" if mojo_qkv else ("Mojo FFN" if mojo_ffn else "standard Metal")
            print("  Local profile  ", kernel if tuned != 0 else "unmeasured · standard Metal")
        print("  Context        ", context, "tokens")
        if serve:
            print("  Reply           Per request")
        else:
            print("  Reply          ", tokens, "tokens · up to", context - tokens, "for input and template")
        if device != "cpu":
            print("  Accelerator    ", selected.id, " · ", selected.name, " · ", selected.free_mib, "MiB available")
        elif request == "auto":
            print("  Fallback        No supported GPU reported by this build")
    mem.apply(command, model, head, context, device, selected.id, explain)
    if mtp:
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
        print("  KV             ", mem.key_type if mem.key_type else "f16", "/", mem.value_type if mem.value_type else "f16")
        if mem.cache and mem.cache != "0":
            print("  Expert cache   ", mem.cache, "MiB" if mem.cache != "auto" else "via backend")
        print("  Speed           Unmeasured for this configuration")
        print("  GGUF           ", model)
        print("  Backend        ", binary)
        return
    if not serve:
        var styled = terminal == 2 and not plain
        set_option("BLAZER_UI", "color" if styled else "plain")
        if not styled and mode == "chat":
            command.extend(["--color", "off"])
        if plain and mode == "chat":
            command.append("--simple-io")
    set_option("BLAZER_CONTEXT", String(context))
    if stats or (terminal > 0 and not serve and not plain):
        set_option("BLAZER_STATS", "1")
    launch(command^)


def main():
    try:
        run()
    except e:
        print("Blazer  · ", e, file=stderr)
        _ = external_call["exit", Int32](Int32(2))
