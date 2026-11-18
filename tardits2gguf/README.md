# tardits2gguf

Python tooling for the TARDITS <-> llama.cpp port.

| file | purpose |
|---|---|
| `src/tardits2gguf/convert.py` | checkpoint + YAML + vocab -> GGUF (`tardits` = RAT/recurrent, `tardits-hyper` = HyperFormer/attention) |
| `src/tardits2gguf/goldens.py` | dump PyTorch reference logits/greedy for the parity tests (RAT uses the `step` recurrence, never the training scan) |
| `tools/tardits_parity.cpp` | decode one token, compare logits to a raw f32 golden |
| `tools/tardits_prefill.cpp` | prefill N tokens (with `n_ubatch`), compare last logits + greedy chain |
| `tools/check_parity.sh` | run all four numeric checks (RAT + hyper, single-step + prefill-44) |

```bash
export UV_CACHE_DIR="$PWD/../.uv-cache"
uv run python -m tardits2gguf.convert \
  --ckpt ~/Projects/Deeps/LinA/.cache/rat2/rat_l1_45m_22k.pt \
  --config ~/Projects/Deeps/LinA/experiments/configs/fineweb/rat_l1_45m.yaml \
  --vocab ~/Projects/Deeps/LinA/.cache/kaggle/prep-out/fineweb/vocab.txt \
  -o ../models/tardits/rat45m.gguf

../tardits2gguf/tools/check_parity.sh   # from the repo root
```

The checkpoints, configs and vocabs are read from the read-only LinA research tree
(`~/Projects/Deeps/LinA`); see `AGENTS.d/lina.md` in the main repo.
