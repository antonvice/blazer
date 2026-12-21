"""Inspect the installed stock primitives at Qwen3.5-4B attention shapes."""
import io
import json
import re
import time
import mlx.core as mx

print(json.dumps(dict(device=mx.device_info(), mlx=mx.__version__)), flush=True)
mx.random.seed(71)
for queries, width in [(128, 128), (2048, 2048), (128, 4096), (2048, 4096),
                       (128, 16384), (512, 16384), (2048, 16384), (128, 65536), (512, 65536), (2048, 65536)]:
    def rand(n, h):
        return mx.random.normal((1, n, h, 256), dtype=mx.bfloat16).transpose(0, 2, 1, 3)
    q, k, v = rand(queries, 16), rand(width, 4), rand(width, 4)
    mx.eval(q,k,v)
    def forward():
        return mx.fast.scaled_dot_product_attention(q,k,v,scale=1/16,mask="causal")
    f=io.StringIO()
    y=forward()
    mx.export_to_dot(f,y)
    labels=re.findall(r'label ="([^"]+)"',f.getvalue())
    path=[op for op in labels if op in ('ScaledDotProductAttention','Matmul','Softmax')]
    mx.eval(y)
    times=[]
    for _ in range(3):
        start=time.perf_counter()
        mx.eval(forward())
        times.append(round((time.perf_counter()-start)*1000,4))
    print(json.dumps(dict(q=queries,kv=width,graph=path,ms=times)), flush=True)
    del q,k,v,y
    mx.clear_cache()
