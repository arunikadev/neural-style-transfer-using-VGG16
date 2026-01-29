# Neural Style Transfer with PyTorch 🎨

A PyTorch implementation of **Neural Style Transfer** - an artistic image synthesis technique that combines the content of one image with the artistic style of another using deep learning.

##  About

Neural Style Transfer uses Convolutional Neural Networks (CNNs) to extract and recombine image features at different layers. This project uses a pretrained **VGG16** model to:
- Extract content features from deeper layers (captures structural information)
- Extract style features from multiple layers (captures textures and patterns)
- Optimize an output image to minimize both content and style loss

The result is a new image that maintains the content structure while adopting the artistic style of a reference painting or photograph.

##  Features

- **VGG16-based architecture** for robust feature extraction
- **Customizable content and style weights** to control the blend
- **GPU acceleration** support for faster training
- **Gram matrix** computation for style representation
- **Real-time visualization** during optimization
- **Bug-fixed implementation** with proper loss accumulation

##  Project Structure

```
neural_style_transfer/
├── data/
│   ├── content/          # Content images
│   └── style/            # Style reference images
├── src/
│   ├── model.py          # VGG16-based NST model
│   ├── criterion.py      # Loss function (FIXED)
│   └── utils.py          # Helper functions
├── yayat.ipynb           # Main training notebook
├── training_loop_example.py  # Complete training example
└── environment.yml       # Conda environment
```

##  Recent Bug Fixes

### Critical Fixes Applied:
1. **Fixed operator precedence** in `criterion.py`:
   - Changed `=+` to `+=` for proper loss accumulation
   - Previous bug: `content_loss =+ mse_loss()` resulted in no accumulation

2. **Fixed variable mismatch** in style loss:
   - Corrected loop to use `style_features` and `output_styles`
   - Previous bug: used `content_features` instead of `style_features`

3. **Added missing training loop** with proper optimizer setup

## Installation

### Step 1: Download the Repository
```bash
# Clone the repository
git clone https://github.com/WiraDKP/neural_style_transfer.git
cd neural_style_transfer/
```

### Step 2: Install Miniconda

**Windows:**
- Download: [Miniconda Windows 64-bit](https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe)
- Install and run `Anaconda Prompt`

**macOS:**
- Download: [Miniconda Mac OS X 64-bit](https://repo.anaconda.com/miniconda/Miniconda3-latest-MacOSX-x86_64.pkg)
- Install and run Terminal

**Linux:**
```bash
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh
```

### Step 3: Install Jupyter
```bash
conda install --name base jupyter nb_conda_kernels
```

### Step 4: Create Environment
```bash
conda env create -f environment.yml
```

### Step 5: Verify Installation
```bash
python check_installation.py
```

Expected output:
```
✓ jupyter telah terinstall dengan baik
✓ nb_conda_kernels telah terinstall dengan baik
✓ Environment style_transfer terdeteksi
✓ Package telah terinstall dengan baik di dalam environment style_transfer
✓ Instalasi berjalan dengan baik. Selamat belajar!
```

## Usage

### Quick Start with Notebook
```bash
jupyter notebook nst_model.ipynb
```

### Programmatic Usage
```python
import torch
from torch import optim
from src.model import NeuralStyleTransfer
from src.criterion import criterion
from src.utils import load_image, draw_styled_image

# Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = NeuralStyleTransfer().to(device)

# Load images
content = load_image("data/content/najwa.jpg", transform).to(device)
style = load_image("data/style/barli.jpg", transform).to(device)

# Initialize output image (clone of content)
output = content.clone().requires_grad_(True)

# Optimizer - optimizes the OUTPUT image, not model parameters
optimizer = optim.AdamW([output], lr=0.05)

# Extract features once
content_features = model(content, layers=["4", "8"])
style_features = model(style, layers=["8", "13"])

# Training loop
for epoch in range(10000):
    output_content = model(output, layers=["4", "8"])
    output_styles = model(output, layers=["8", "13"])
    
    loss = criterion(content_features, style_features, 
                    output_content, output_styles)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if epoch % 1000 == 0:
        print(f'Epoch {epoch} || Loss: {loss.item():.5f}')
        draw_styled_image(output)
```

##  Key Parameters

- **Content Weight**: Controls content preservation (default: `1`)
- **Style Weight**: Controls style strength (default: `1e6`)
- **Learning Rate**: Optimization step size (default: `0.05`)
- **Layers**: Feature extraction points
  - Content: `["4", "8"]` (deeper layers)
  - Style: `["8", "13"]` (multiple layers for texture)

## How It Works

1. **Feature Extraction**: VGG16 extracts features from content and style images
2. **Gram Matrix**: Computes style representation using feature correlations
3. **Loss Calculation**:
   - Content Loss = MSE between content and output features
   - Style Loss = MSE between style and output Gram matrices
   - Total Loss = α × Content Loss + β × Style Loss
4. **Optimization**: Update output image pixels to minimize total loss

## Image References

- [Logo HUT Kemerdekaan RI ke-75](https://www.setneg.go.id/view/index/peringatan_hari_ulang_tahun_ke_75_kemerdekaan_republik_indonesia_tahun_2020)
- [Fruit Seller by Barli Sasmitawinata](http://harajukushina.blogspot.com/2014/02/gambar-lukisan-karya-seni-barli.html)
- [Lukisan by Delsy Syamsumar](http://artkimianto.blogspot.com/2010/02/pelukis-legendaris-delsy-syamsumar.html)
- Foto Najwa Shihab - [@najwashihab](https://www.instagram.com/najwashihab/)
- [Doki-doki Literature Club Sketch](https://knowyourmeme.com/photos/1305762-doki-doki-literature-club)

## License

This project is for educational purposes. Please respect original artwork copyrights.

##  Credits

Based on the Neural Style Transfer technique from:
- Gatys et al., "A Neural Algorithm of Artistic Style" (2015)


---

