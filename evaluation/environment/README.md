# Environment

The machine and the package versions these numbers were produced on. `pip_freeze.txt` lists the
117 packages as installed; `requirements.txt` in `code/` pins the direct dependencies and leaves
`torch` to the CUDA version of the machine.

| | |
| --- | --- |
| Hardware | 2× NVIDIA GeForce RTX 4090, 24,564 MiB each; 32 cores; 125 GB RAM |
| Driver | 560.35.05 |
| OS | Ubuntu 22.04.5 LTS, kernel 6.8.0-106-generic |
| Python | 3.12.14 |
| torch | 2.14.0+cu126 |
| transformers | 4.57.6 |
| optuna | 5.0.0 |
| peft | 0.17.1 |
| scikit-learn | 1.9.0 |
| Attention | eager (`RQ4_ATTN_IMPL` default), cuDNN SDP off |

`setup.sh` built this environment: it creates the 3.12 venv with uv, installs torch from the cu126
index before the pinned requirements, and pre-downloads the four model checkpoints plus
`all-mpnet-base-v2` for the near-duplicate diagnostic. `setup.log` is its output.

## Recreating it

```bash
bash setup.sh                       # or, without uv:
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r code/requirements.txt
```

Seeds, and what a rerun does and does not reproduce, are in the package README.
