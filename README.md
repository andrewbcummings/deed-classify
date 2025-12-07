# Mortgage Deed Classifier

A deep learning classifier for categorizing mortgage deed documents.

## Setup

### 1. Install CUDA Toolkit
Ensure you have CUDA 11.8+ installed for RTX 4070 support.

### 2. Create Environment
```bash
conda create -n deed-classify python=3.10
conda activate deed-classify
```

### 3. Install PyTorch with CUDA
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 4. Install Other Dependencies
```bash
pip install -r requirements.txt
```

## Project Structure

```
deed-classify/
├── data/
│   ├── raw/           # Place your raw mortgage deed data here
│   ├── processed/     # Preprocessed data will be stored here
│   └── splits/        # Train/val/test splits
├── models/
│   └── checkpoints/   # Model checkpoints
├── src/               # Source code (to be created)
├── config.yaml        # Training configuration
├── requirements.txt   # Python dependencies
└── TRAINING_PLAN.md   # Detailed training plan
```

## Quick Start

1. **Prepare your data**: Place mortgage deed files in `data/raw/`
2. **Update config.yaml**: Set number of classes and adjust hyperparameters
3. **Run preprocessing**: (Script to be created)
4. **Train model**: (Script to be created)

## Next Steps

See `TRAINING_PLAN.md` for detailed information about:
- Data preparation strategies
- Model architecture options
- Training pipeline
- Evaluation metrics

## GPU Requirements

- RTX 4070 (12GB VRAM) - Compatible
- CUDA 11.8+ recommended
- Check GPU: `nvidia-smi`

