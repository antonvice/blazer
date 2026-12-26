"""Create a small, untrained Qwen3.5 MoE routing fixture from local Q4_K_M blocks."""
from pathlib import Path
import gguf
import numpy as np

source = gguf.GGUFReader('.cache/models/Qwen3.5-0.8B-Q4_K_M.gguf')
out = Path('.cache/moe-io/fixture16.gguf')
out.parent.mkdir(parents=True, exist_ok=True)
writer = gguf.GGUFWriter(out, 'qwen35moe')
for key, field in source.fields.items():
    if key.startswith('GGUF.') or key in ('general.architecture', 'qwen35.block_count', 'qwen35.nextn_predict_layers'):
        continue
    writer.add_key_value(key.replace('qwen35.', 'qwen35moe.'), field.contents(), field.types[0], field.types[-1])
writer.add_block_count(16)
writer.add_expert_count(14)
writer.add_expert_used_count(2)
writer.add_expert_feed_forward_length(256)
writer.add_expert_shared_feed_forward_length(3584)
rng = np.random.default_rng(5)
for t in source.tensors:
    name = t.name
    if name.startswith('blk.') and int(name.split('.')[1]) >= 16:
        continue
    if '.ffn_' not in name:
        writer.add_tensor(name, t.data, raw_dtype=t.tensor_type)
        continue
    prefix, kind = name.split('.ffn_')
    if kind == 'gate.weight':
        writer.add_tensor(prefix+'.ffn_gate_inp.weight', rng.normal(0, .03, (14, 1024)).astype('f'))
        writer.add_tensor(prefix+'.ffn_gate_inp_shexp.weight', np.zeros(1024, 'f'))
    writer.add_tensor(name.replace('.weight', '_shexp.weight'), t.data, raw_dtype=t.tensor_type)
    # Split 3,584 channels into distinct experts without changing any quantization block.
    rows = t.data.reshape(1024, 14, -1).swapaxes(0, 1) if kind=='down.weight' else t.data.reshape(14, 256, -1)
    writer.add_tensor(name.replace('.weight', '_exps.weight'), rows.copy(), raw_dtype=t.tensor_type)
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file(progress=False)
writer.close()
