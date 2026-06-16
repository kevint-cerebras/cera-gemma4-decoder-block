# Gemma 4 Decoder Block On Cera

This workspace brings up one complete `sliding_attention` decoder block from `google/gemma-4-31B-it` through the public `cera` Python API on the local NumPy backend.

It reconstructs layer 0 from the Hugging Face text model source:

- input RMSNorm
- Q/K/V projections
- Q/K RMSNorm
- position-dependent RoPE
- grouped-query causal attention
- output projection
- post-attention RMSNorm and residual
- gated MLP with `gelu_pytorch_tanh`
- post-FFN RMSNorm and residual
- `layer_scalar`

Run it with:

```bash
cd /cb/home/kevint/cera-gemma4-decoder-block
PYTHONPATH=/cb/home/kevint/monolith-edsl-primitives/py_root \
  /cb/home/kevint/monolith-edsl-primitives/python/python-x86_64/bin/python3.11 \
  ./run_gemma4_decoder_block.py
```

Outputs are written under:

- `runs/`: Cera compile/run workdirs
- `results/`: interface, graph, and numeric comparison summaries
