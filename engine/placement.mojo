"""Plan a single GGUF worker. The backend still checks actual allocations."""
from std.ffi import external_call
from local_models import set_option

comptime MiB = 1 << 20


def kv_bytes(elements: Int, kind: String) -> Int:
    if kind == "f8_e4m3":
        return elements
    if kind == "q8_0":
        return elements * 34 // 32
    if kind == "q4_0" or kind == "iq4_nl":
        return elements * 18 // 32
    if kind == "q4_1":
        return elements * 20 // 32
    if kind == "q5_0" or kind == "q5_1":
        return elements * (22 if kind == "q5_0" else 24) // 32
    return elements * (4 if kind == "f32" else 2)


struct Placement:
    var auto_plan: Bool
    var cap: Int
    var cpu_moe: Bool
    var cpu_layers: Int
    var cache: String
    var ssd: Bool
    var batch: Int
    var stats: Bool
    var prefetch: Int
    var share: String
    var fit: String
    var key_type: String
    var value_type: String

    def __init__(out self):
        self.auto_plan = False
        self.cap = 0
        self.cpu_moe = False
        self.cpu_layers = 0
        self.cache = ""
        self.ssd = False
        self.batch = 0
        self.stats = False
        self.prefetch = -1
        self.share = ""
        self.fit = ""
        self.key_type = ""
        self.value_type = ""

    def experts(self) -> Bool:
        return self.cpu_moe or self.cpu_layers > 0 or (self.cache != "" and self.cache != "0") or self.ssd or self.stats or self.prefetch > 0 or self.share != ""

    def requested(self) -> Bool:
        return self.experts() or self.auto_plan or self.cache or self.prefetch >= 0 or self.fit or self.key_type or self.value_type

    def select(mut self, model: String, draft: String, context: Int, explain: Bool, metal: Bool) raises:
        var info = List[Int](length=14, fill=0)
        var arch = List[UInt8](length=64, fill=0)
        var quant = List[UInt8](length=64, fill=0)
        var path = model + "\0"
        var head = draft + "\0"
        if not external_call["blazer_memory", Int32](path.unsafe_ptr(), head.unsafe_ptr(), info.unsafe_ptr(), arch.unsafe_ptr(), quant.unsafe_ptr()):
            raise Error("Cannot inspect GGUF weights or shards at ", model)
        if explain:
            print("  Architecture   ", String(unsafe_from_utf8_ptr=arch.unsafe_ptr()))
            print("  Main type      ", String(unsafe_from_utf8_ptr=quant.unsafe_ptr()), "by stored bytes")
        var count = info[3]
        if self.experts() and not count:
            raise Error("Expert settings require a mixture-of-experts GGUF")
        if self.cpu_layers > info[5]:
            raise Error("More CPU expert layers than decoder blocks")
        if not self.auto_plan:
            return
        if not self.fit:
            self.fit = "on"
        var available = info[0] // MiB
        if not available:
            raise Error("RAM estimate unavailable. Use explicit placement")
        var budget = max(0, available - 1024)
        if self.cap:
            budget = min(self.cap, budget)
        if context > 16777216:
            raise Error("Context too large for memory fitting")
        # Qwen4's lazy n-gram table gathers a handful of rows per token.
        # Budget one 16 KiB Apple Silicon page per lookup, capped at table size.
        var pages = min(info[12], context * min(info[13], 65536) * 16384)
        var total = (info[1] - info[12] + pages + MiB - 1) // MiB
        if explain and info[12]:
            print("  File           ", info[1] // MiB, "MiB · lazy table", info[12] // MiB, "MiB · active estimate", pages // MiB, "MiB")
        var routed = info[2] // MiB
        var blocks = info[5]
        var full = info[6]
        var heads = info[7]
        var kd = info[8]
        var vd = info[9]
        if blocks > 4096 or heads > 4096 or max(kd, vd, info[10], info[11]) > 65536:
            raise Error("Invalid GGUF dimensions or context for memory fitting")
        var vectors = ((context + 255) // 256 * 256) * full * heads
        var k = vectors * kd
        var v = vectors * vd
        var state = (blocks - full) * info[10] * info[10] * info[11] * 4
        var reserve = 512 + (state + MiB - 1) // MiB
        var kv = (kv_bytes(k, self.key_type) + kv_bytes(v, self.value_type) + MiB - 1) // MiB
        var initial_kv = kv
        if total + kv + reserve > budget and kd and vd and kd % 32 == 0 and vd % 32 == 0:
            if not self.key_type:
                self.key_type = "q8_0"
            if not self.value_type:
                self.value_type = "q8_0"
            kv = (kv_bytes(k, self.key_type) + kv_bytes(v, self.value_type) + MiB - 1) // MiB
        if explain:
            print("  Memory         ", budget, "MiB planning budget ·", available, "MiB available")
            print("  Weights        ", total, "MiB estimated active ·", routed, "MiB routed")
            print("  Context cost   ", kv, "MiB KV ·", reserve, "MiB reserve")
            if initial_kv > kv:
                print("  Adjustment      Reduced KV precision to save", initial_kv - kv, "MiB")
        var overflow = total + kv + reserve > budget
        if overflow and (not metal or not routed or not count or not info[4]):
            raise Error("Short by ", total + kv + reserve - budget, " MiB for resident weights. Reduce context or use a smaller quant")
        if overflow and self.cache == "0":
            raise Error("Weights exceed the plan with the expert cache disabled")
        if overflow and self.cpu_layers and self.cpu_layers < blocks:
            raise Error("Automatic spilling needs all routed layers. Omit --n-cpu-moe")
        if overflow or self.ssd or self.stats or (self.cache and self.cache != "0"):
            var room = budget - (total - routed) - kv - reserve - 64
            if not blocks or not routed or not count or not info[4] or info[4] > count:
                raise Error("Invalid GGUF expert metadata")
            var minimum = max(1, ((info[2] // blocks // count) * (info[4] + 1) + MiB - 1) // MiB)
            if room < minimum:
                raise Error("Short by at least ", minimum - room, " MiB for experts, KV and staging. Reduce context or free memory")
            if not self.cache or self.cache == "auto":
                self.cache = String(min(room, routed + 16))
            elif Int(self.cache) > room:
                raise Error("Requested expert cache exceeds the plan by ", Int(self.cache) - room, " MiB. Try --moe-cache-mib ", room)
            # At least one token's selected experts and a spare bank slot.
            if Int(self.cache) < minimum:
                raise Error("Expert cache too small for one token. Increase the budget or reduce context")
            if overflow and explain:
                print("  Adjustment      Resident plan exceeds budget by", total + kv + reserve - budget, "MiB · use SSD")
            self.ssd = self.ssd or overflow
            if self.ssd:
                var speed = Int(external_call["blazer_disk_mib", Int64](path.unsafe_ptr()))
                if self.prefetch < 0:
                    # Bound extra traffic. A slow disk cannot afford speculative reads.
                    self.prefetch = 1 if speed >= 1024 and Int(self.cache) < routed else 0
                    if self.prefetch:
                        set_option("BLAZER_ADAPT_READS", "1")
                # The smallest Qwen4 bank spans eight layers. Leave room for one
                # full set of experts and a spare before widening the prompt tile.
                if not self.batch:
                    self.batch = 32
                    if (String(unsafe_from_utf8_ptr=arch.unsafe_ptr()) == "qwen4exp" and
                        count == 256 and info[4] == 8 and context >= 4096 and
                        Int(self.cache) * 100 >= 13 * routed and not self.share):
                        self.batch = 512
                if explain:
                    print("  File read      ", speed, "MiB/s sample ·", info[4], "of", count, "experts per layer")

    def apply(mut self, mut command: List[String], model: String, draft: String, context: Int,
              device: String, device_id: String, explain: Bool) raises:
        if self.cpu_moe and self.cpu_layers:
            raise Error("Choose --cpu-moe or --n-cpu-moe")
        if self.batch > 32 and self.share and Float64(self.share) > 0:
            raise Error("Wide expert batches require the full routed layer on Metal")
        self.ssd = self.ssd or self.prefetch > 0
        var discrete = device == "cuda" or device == "rocm"
        var inspect = self.experts() or self.auto_plan
        if discrete:
            if self.cap or self.ssd or self.stats or self.share or self.cache or self.prefetch >= 0:
                raise Error("The unified memory budget and custom expert cache require Metal. Use --fit on or --cpu-moe")
            if not self.fit:
                self.fit = "on"
            self.auto_plan = False
            if explain:
                print("  Placement       GPU layer fitting", self.fit, "· backend checks VRAM at load")
        if inspect:
            self.select(model, draft, context, explain, device == "metal")
        if self.experts() and device == "cpu":
            raise Error("Expert placement needs an accelerator")
        if self.ssd or self.stats:
            if self.cache == "0":
                raise Error("SSD streaming and stats need an expert cache")
            if not self.cache:
                self.cache = "auto"
        if self.cache == "auto":
            if self.fit == "off" or self.cpu_layers:
                raise Error("Automatic expert cache needs --fit on and no partial layer override")
            self.fit = "on"
        var cached = self.cache != "" and self.cache != "0"
        if self.share and not cached:
            raise Error("--moe-cache-cpu-share needs an expert cache")
        if device == "cpu":
            command.extend(["-dev", "none", "-ngl", "0", "--no-op-offload", "--no-kv-offload"])
        else:
            command.extend(["-dev", device_id, "-ngl", "auto" if self.fit == "on" else "999"])
            if self.cpu_layers:
                command.extend(["--n-cpu-moe", String(self.cpu_layers)])
            elif self.cpu_moe or cached:
                command.append("--cpu-moe")
        if cached:
            command.extend(["--no-repack", "--load-mode", "mmap"])
            set_option("LLAMA_MOE_CACHE_DIRECT_IO", "1" if self.ssd else "0")
            if self.ssd and self.batch:
                command.extend(["-ub", String(self.batch)])
                if self.batch > 32:
                    set_option("LLAMA_MOE_CACHE_SEED", "0")
                    set_option("LLAMA_MOE_LAYER_MAJOR", "0")
                    set_option("BLAZER_PROMPT_POLICY", "1", False)
                    set_option("BLAZER_METAL_BANKS", "1", False)
                    if explain:
                        print("  Routing         Host with Metal expert banks")
            if self.ssd or self.stats:
                # File reads and route accounting both need the verified IDs on the host.
                set_option("LLAMA_MOE_CACHE_DEVICE", "0")
                set_option("LLAMA_MOE_CACHE_IN_GRAPH", "0")
            if self.stats:
                set_option("BLAZER_EXPERT_STATS", "1")
            if self.ssd:
                set_option("LLAMA_MOE_CACHE_WARM", "0")
                set_option("BLAZER_LOOKAHEAD", String(max(0, self.prefetch)))
            if explain:
                print("  Expert reads   ", "SSD" if self.ssd else "mmap", "· read ahead", max(0, self.prefetch))
                if self.batch:
                    print("  Prompt batch   ", self.batch, "tokens")
        for option, arg in [("--fit", self.fit), ("--moe-cache-mib", self.cache),
                            ("--moe-cache-cpu-share", self.share), ("--cache-type-k", self.key_type),
                            ("--cache-type-v", self.value_type)]:
            if arg:
                command.extend([option, arg])
        if explain and external_call["blazer_terminal", Int32]() == 0:
            print("Backend options", command)
