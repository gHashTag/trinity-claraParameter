# Baseline Reproduction — Parameter Golf

**Target**: 1.2244 BPB (Leaderboard #1: signalrush)

## Setup

```bash
cd ~/trinity-claraParameter
# Create venv
python3 -m venv .venv
source .venv/bin/activate

# Clone parameter-golf upstream for reference
git clone https://github.com/openai/parameter-golf.git upstream

# Check baseline config
cat upstream/configs/gptq-lite.yaml
```

## Baseline Configuration (from OpenAI repo)

Expected configuration for 1.2244 BPB result:
- Model: 10L/512d (11 layers, 512 hidden, ~13M params)
- Quantization: GPTQ-lite with clip search
- QAT: 0.15 (quantization-aware training)
- Optimization: XSA4 + Partial RoPE + VRL + VE128

## Commands

```bash
# Download dataset (verify first)
python scripts/download_wikitext.py

# Run baseline training
python train_gpt.py --config configs/baseline/gptq-lite.yaml

# Evaluate
python eval.py --checkpoint checkpoints/baseline_final.pt --dataset wikitext --metrics bpb
```

## Local CPU Training

If H100 not available, can train on CPU to see:
1. Training curves convergence
2. Loss landscape
3. Whether architecture is viable

**Note**: CPU training will be slow but allows debugging pipeline.
