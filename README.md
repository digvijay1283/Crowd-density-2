# MCNN Crowd Counting - Setup Instructions

## Installation

1. **Install Python Dependencies**
```bash
pip install -r requirements.txt
```

2. **For GPU Support (Recommended)**
```bash
# For CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

## Data Preparation

### Option 1: Use Your Existing Frame Images

Since you have frame images in the `frames/` directory, you need to:

1. **Create annotations** for your images
2. **Organize data structure** as follows:

```
CROWD DENSITY/
├── data/
│   ├── images/
│   │   ├── seq_000001.jpg
│   │   ├── seq_000002.jpg
│   │   └── ...
│   └── annotations/
│       ├── seq_000001.json  # or .txt
│       ├── seq_000002.json
│       └── ...
├── index.py
├── requirements.txt
└── README.md
```

### Option 2: Download Public Datasets

You can use public crowd counting datasets like:
- **ShanghaiTech**: https://github.com/desenzhou/ShanghaiTechDataset
- **UCF-CC-50**: https://www.crcv.ucf.edu/data/ucf-cc-50/
- **UCSD**: http://www.svcl.ucsd.edu/projects/peoplecnt/

## Annotation Format

### JSON Format (Recommended)
```json
{
  "points": [
    {"x": 100, "y": 150},
    {"x": 200, "y": 300},
    {"x": 150, "y": 250}
  ]
}
```

### TXT Format
```
100,150
200,300
150,250
```

## Quick Start

### 1. Prepare Your Data
```python
# If you have existing frames, create a simple annotation script
python prepare_data.py  # (we'll create this)
```

### 2. Train the Model
```bash
python index.py --data_root ./data --batch_size 4 --epochs 100
```

### 3. With Custom Parameters
```bash
python index.py \
    --data_root ./data \
    --batch_size 8 \
    --epochs 200 \
    --lr 1e-5 \
    --pretrain_epochs 50 \
    --device cuda
```

## Model Architecture

The MCNN consists of:
- **3 parallel CNN columns** with different receptive fields
- **Geometry-adaptive density map** generation
- **Two-stage training**: pre-training + fine-tuning

## Expected Performance

With proper training data:
- **Dense crowds**: MAE < 150
- **Sparse crowds**: MAE < 30
- **Training time**: 2-4 hours on GPU

## Troubleshooting

### Common Issues:

1. **CUDA out of memory**: Reduce batch_size
2. **No annotations**: Create dummy annotations for testing
3. **Poor performance**: Ensure proper data augmentation and sufficient training data

### GPU Requirements:
- **Minimum**: 4GB VRAM
- **Recommended**: 8GB+ VRAM





SYNTHOBRAINS-Crowd-Density/
├── index.py                    # Main MCNN implementation
├── predict.py                  # Prediction interface
├── head_detection.py           # Head detection methods
├── accurate_counter.py         # Accurate counting
├── prepare_data.py             # Data preparation
├── test_frame.py              # Testing utilities
├── quick_test.py              # Quick tests
├── requirements.txt           # Dependencies
├── README.md                  # Documentation
├── STATUS_REPORT.md           # Project status
├── quick_start.bat            # Setup script
└── .gitignore                 # This file