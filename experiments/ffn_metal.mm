// Compare one captured gate/up/SwiGLU with the same three-node stock ggml
// graph. Both paths use resident weights and wait for completion on every call.
#import <Metal/Metal.h>
#include "ffn_stock.h"
#include "json.hpp"
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
extern "C" void lab_pack_ffn(const void *, void *, size_t);

static json check(const float *actual, const float *expected, size_t n) {
    double mse = 0, norm = 0, peak = 0;
    for (size_t i = 0; i < n; i++) {
        double diff = double(actual[i]) - expected[i];
        if (!std::isfinite(diff)) throw std::runtime_error("nonfinite output");
        peak = std::max(peak, std::abs(diff));
        mse += diff * diff;
        norm += double(expected[i]) * expected[i];
    }
    if (!norm || mse > 1e-8 * norm) throw std::runtime_error("relative L2 exceeds 0.0001");
    return {{"max_abs", peak}, {"relative_l2", std::sqrt(mse / norm)}};
}

int main(int argc, char **argv) try {
    @autoreleasepool {
        bool packed = argc == 4 && std::string(argv[3]) == "--pack";
        if (argc != 3 && !packed) throw std::runtime_error("usage: ffn-metal CAPTURE_DIR SOURCE.metal [--pack]");
        auto dir = std::string(argv[1]) + "/";
        auto in = read_file(dir + "input.f32"), ref = read_file(dir + "swiglu.f32");
        auto gate = read_file(dir + "gate.q4k"), up = read_file(dir + "up.q4k");
        const uint32_t width = in.size() / 4, rows = ref.size() / 4, blocks = width / 256;
        if (!width || width % 256 || !rows || rows % 4 || in.size() != width*4 || ref.size() != rows*4 ||
            gate.size() != 144ull * blocks * rows || up.size() != gate.size())
            throw std::runtime_error("unsupported Q4_K shape");
        auto expected = reinterpret_cast<const float *>(ref.data());
        StockFFN baseline(in, gate, up, rows);
        auto stock = [&] {
            if (!baseline.compute()) throw std::runtime_error("stock graph failed");
        };
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [device newCommandQueue];
        NSError *error = nil;
        NSString *source = [NSString stringWithContentsOfFile:@(argv[2]) encoding:NSUTF8StringEncoding error:&error];
        if (!source) throw std::runtime_error(error.localizedDescription.UTF8String);
        auto lib = [device newLibraryWithSource:source options:nil error:&error];
        if (!lib) throw std::runtime_error(error.localizedDescription.UTF8String);
        auto pipeline = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"fused"] error:&error];
        if (!pipeline) throw std::runtime_error(error.localizedDescription.UTF8String);
        if (pipeline.threadExecutionWidth != 32) throw std::runtime_error("expected a 32-lane SIMD group");
        auto upload = [&](const std::vector<char> &v) {
            return [device newBufferWithBytes:v.data() length:v.size() options:MTLResourceStorageModeShared];
        };
        auto start_pack = Clock::now();
        auto weights = [&](const std::vector<char> &v) {
            if (!packed) return upload(v);
            auto dst = [device newBufferWithLength:160ull * blocks * rows options:MTLResourceStorageModeShared];
            if (!dst) throw std::runtime_error("packed buffer allocation failed");
            lab_pack_ffn(v.data(), dst.contents, blocks * rows);
            return dst;
        };
        auto mg = weights(gate), mu = weights(up);
        auto prepare_us = std::chrono::duration<double, std::micro>(Clock::now() - start_pack).count();
        auto mx = upload(in);
        auto my = [device newBufferWithLength:ref.size() options:MTLResourceStorageModeShared];
        if (!mg || !mu || !mx || !my || !queue) throw std::runtime_error("Metal allocation failed");
        auto fused = [&] {
            auto cmd = [queue commandBuffer];
            auto enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pipeline];
            [enc setBuffer:mg offset:0 atIndex:0];
            [enc setBuffer:mu offset:0 atIndex:1];
            [enc setBuffer:mx offset:0 atIndex:2];
            [enc setBuffer:my offset:0 atIndex:3];
            [enc setBytes:&blocks length:sizeof(blocks) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(rows/4,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) throw std::runtime_error("Metal kernel failed");
        };
        json result = {{"width", width}, {"rows", rows}, {"weight_bytes", gate.size()+up.size()},
                       {"device", device.name.UTF8String}, {"packed", packed}, {"prepare_us", prepare_us},
                       {"metal_weight_bytes", mg.length + mu.length}};
        auto timed = [](auto &fn) {
            auto start = Clock::now();
            fn();
            return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        };
        for (int i = -12; i < 80; ++i) @autoreleasepool {
            double a, b;
            if (i % 2) { a = timed(stock); b = timed(fused); }
            else { b = timed(fused); a = timed(stock); }
            if (i >= 0) result["pairs_us"].push_back({a, b});
        }
        std::vector<float> answer(rows);
        ggml_backend_tensor_get(baseline.y, answer.data(), 0, ref.size());
        result["stock"] = check(answer.data(), expected, rows);
        result["fused"] = check(static_cast<float *>(my.contents), expected, rows);
        std::cout << result.dump() << '\n';
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
