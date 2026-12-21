#pragma once
// MLX 0.32.4 / Metal. Schedule packed group-64 GEMM without a host wait.
#include <mlx/mlx.h>
#include <mlx/primitives.h>
#include <mlx/backend/metal/device.h>
#include <filesystem>

namespace lab {
namespace mx = mlx::core;
namespace detail {
struct Layout {
    const char *op;
    int tokens, threads_per_channel;
    bool bf16;
};
inline constexpr Layout mini{"mini",16,2,true}, mid{"mid",24,2,true};

class AffineTile final : public mx::UnaryPrimitive {
    std::string library;
    Layout layout;
public:
    AffineTile(mx::Stream stream, int bits, Layout kernel)
        : UnaryPrimitive(stream), library(kernel.op+std::to_string(bits)), layout(kernel) {}
    const char *name() const override { return "MojoAffineTile"; }
    void eval_cpu(const std::vector<mx::array>&, mx::array&) override {
        throw std::runtime_error("Mojo affine tiles require Metal");
    }
    void eval_gpu(const std::vector<mx::array>& inputs, mx::array& out) override {
        static const auto dir=std::filesystem::absolute(".cache/affine-tile").string();
        auto& device=mx::metal::device(stream().device);
        auto* lib=device.get_library(library,dir);
        auto* kernel=device.get_kernel(lib->functionNames()->object<NS::String>(0)->utf8String(),lib);
        auto& enc=mx::metal::get_command_encoder(stream());
        out.set_data(mx::allocator::malloc(out.nbytes()));
        enc.set_compute_pipeline_state(kernel);
        // Bind the actual buffers for MLX dependency tracking and residency.
        // Mojo's AIR entry point takes their byte addresses in slots 0 to 4.
        auto address=[](const mx::array& a) {
            return static_cast<const MTL::Buffer*>(a.buffer().ptr())->gpuAddress()+a.offset();
        };
        for(int i=0;i<4;i++) {
            enc.set_input_array(inputs[i],8+i);
            enc.set_bytes(address(inputs[i]),i);
        }
        enc.set_output_array(out,12);
        enc.set_bytes(address(out),4);
        const int m=out.shape(0), n=out.shape(1), k=inputs[3].shape(1);
        int t=layout.tokens;
        enc.set_bytes(k,5); enc.set_bytes(n,6); enc.set_bytes(t?m:0,7);
        enc.dispatch_threads(MTL::Size(n*layout.threads_per_channel,t?(m+t-1)/t:m,1),MTL::Size(t?128:64,1,1));
    }
};

inline mx::array project(const mx::array& x, const mx::array& w, const mx::array& s,
                         const mx::array& b, int bits, Layout layout) {
    auto stream=mx::default_stream(mx::default_device());
    if(stream.device.type!=mx::Device::gpu || (bits!=2 && bits!=4) ||
       x.ndim()!=2 || w.ndim()!=2 || s.ndim()!=2 || s.shape()!=b.shape() ||
       x.dtype()!=mx::bfloat16 || w.dtype()!=mx::uint32 || s.dtype()!=mx::bfloat16 || b.dtype()!=mx::bfloat16 ||
       x.shape(0)<2 || x.shape(0)>65535 || x.shape(1)<=0 || w.shape(0)<=0 || w.shape(0)>INT_MAX/8 ||
       w.shape(0)%(layout.threads_per_channel==1?128:64) || x.shape(1)%(layout.tokens?64:512) ||
       x.shape(1)/(32/bits)!=w.shape(1) ||
       s.shape(0)!=w.shape(0) || s.shape(1)!=x.shape(1)/64)
        return mx::quantized_matmul(x,w,s,b,true,64,bits);
    auto op=std::make_shared<AffineTile>(stream,bits,layout);
    auto type=layout.bf16?mx::bfloat16:mx::float32;
    auto row=[](const mx::array& a) { return a.is_available() && a.flags().row_contiguous ? a : mx::contiguous(a); };
    mx::array y({x.shape(0), w.shape(0)},type,op,{row(w),row(s),row(b),row(mx::astype(x,type))});
    return mx::astype(y,mx::bfloat16);
}
} // namespace detail

inline mx::array affine_mm(const mx::array& x, const mx::array& w, const mx::array& s,
                           const mx::array& b, int bits) {
    // Only replace MLX for the measured M4 batch-one prefill ranges.
    bool batch=x.ndim()==3 && x.shape(0)==1 && w.ndim()==2;
    int m=batch?x.shape(1):x.ndim()==2?x.shape(0):0;
    auto device=mx::default_device();
    if(!((m>=15 && m<=(bits==2?24:16)) || (m>=33 && m<=48)) ||
       device.type!=mx::Device::gpu ||
       std::string_view(mx::metal::device(device).mtl_device()->name()->utf8String())!="Apple M4")
        return mx::quantized_matmul(x,w,s,b,true,64,bits);
    auto y=detail::project(batch?mx::squeeze(x,0):x,w,s,b,bits,m<=16?detail::mini:detail::mid);
    return batch?mx::expand_dims(y,0):y;
}
} // namespace lab
