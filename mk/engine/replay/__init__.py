"""c07 CPU single-layer / single-query replay of the official DeepSeek-V4.1 reference (mk41 DESIGN 7.5 L7/L10, F18).

rio     page-cache-free readers: safetensors tensors by name, npz members/rows, MX store expert records
layer   LayerReplay: one official model.py Block on the meta device, its weights attached by tensor, lazy MX experts
rows    single prefill queries, cache-row recompute (window, ratio-2 ckv/ik, L20 ckv/ik), bit-identical lean kernels
topk    device rule (score desc, index asc), hierarchical tie adjudication
Runner and validation: mk/tests/c07_layer_replay.sh (F1 L2/L14/L19, F5 L20/L24, 1M synthetic query).
"""
