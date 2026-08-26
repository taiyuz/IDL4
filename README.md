# Transformer internals (CMU 11-785 HW4)

Course assignment: implement transformer pieces from first principles, then wire a decoder-only language model and an encoder–decoder ASR model.

This is homework, not a production system and not original research. The repo still contains the course starter (notebooks, tests, data subset, leftover TODO comments). Student work is mainly in `mytorch/` (NumPy autograd attention) and filled-in modules under `hw4lib/`.

Interview surface: scaled-dot-product and multi-head attention (forward + backward), Pre-LN residuals, causal/padding masks, CTC head, greedy and beam decoding.

## What was implemented

- `mytorch/nn/`: NumPy `Linear`, `Softmax`, `ScaledDotProductAttention`, `MultiHeadAttention` with backward. PyTorch-like shapes for the course tests.
- `hw4lib/model/`: Pre-LN decoder-only transformer (causal LM) and encoder–decoder transformer (ASR) on `torch.nn.MultiheadAttention`, plus speech embedding, CTC head, optional weight tying and layer drop.
- `hw4lib/decoding/sequence_generator.py`: greedy search, beam search, and temperature / top-k / top-p sampling.

Still starter: `HW4P1_nb.ipynb`, `HW4P2_Student_Starter_Notebook (1).ipynb`, `tests/` (custom harness, not pytest), `hw4_data_subset/`. Ignore `.deps/`, `.DS_Store`, and `__pycache__`.

## Architecture

```mermaid
flowchart LR
  subgraph p1 [HW4P1 causal LM]
    tok[token embed plus PE] --> dec[self-attention decoder stack]
    dec --> logits[vocab logits]
  end
  subgraph p2 [HW4P2 ASR]
    fbank[fbank features] --> se[SpeechEmbedding]
    se --> enc[encoder stack]
    enc --> ctc[CTC head]
    enc --> xdec[cross-attention decoder]
    xdec --> asr[token logits]
  end
```

## Stack

Python 3.12, NumPy, PyTorch 2.5. Course `requirements.txt` also pins notebook tooling, wandb, and kaggle.

## Run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m tests.test_mytorch
```

Other files under `tests/` use the same `TestingFramework` (`python -m tests.test_transformer_decoder_only`, and so on). Notebooks expect the repo root as cwd. Full speech data is the course Kaggle set, not in this repo.

## Status

Course-originated. Autograd attention and transformer wiring are filled in; there is no trained production ASR/LM checkpoint here. Do not treat this as independent research.

No license file. Course starter materials belong to CMU 11-785; student implementations are in this repo for portfolio review.
