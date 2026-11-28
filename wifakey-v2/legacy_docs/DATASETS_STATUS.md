# Datasets Status and Usage Guide

## Available Datasets

### ✅ ORL Face Dataset
- **Status**: ✅ Downloaded and Ready
- **Location**: `data/orl_faces/`
- **Size**: 400 images
- **Subjects**: 40 (s1 through s40)
- **Format**: .pgm files
- **Usage**: `dataset_name='orl'`

### ✅ LFW (Labeled Faces in the Wild) Dataset
- **Status**: ✅ Integrated and Ready
- **Location**: `data/lfw/`
- **Size**: 13,233 images
- **Subjects**: 5,749 unique people
- **Format**: .jpg files
- **Usage**: `dataset_name='lfw'`

### ⚠️ CASIA Dataset
- **Status**: ⚠️ Archive extracted, checking contents
- **Location**: `data/Casia/` or `data/casia/`
- **Usage**: `dataset_name='casia'` (if available)

### 📁 Custom Dataset
- **Status**: Ready for your images
- **Location**: `data/images/`
- **Usage**: `dataset_name='custom'`

---

## Total Available Images

**Total: 13,633 images**
- ORL: 400 images
- LFW: 13,233 images
- CASIA: Checking...
- Custom: 0 (add your own)

---

## How to Use Different Datasets

### Option 1: Use ORL (Small, Fast)
```python
from pipeline_end_to_end import BiometricKeyPipeline

pipeline = BiometricKeyPipeline()
train, test, _ = pipeline.prepare_dataset('orl')
pipeline.train_pca_model(train, n_components=50)
```

### Option 2: Use LFW (Large, Better Results)
```python
pipeline = BiometricKeyPipeline()
train, test, _ = pipeline.prepare_dataset('lfw')
pipeline.train_pca_model(train, n_components=100)  # More components for larger dataset
```

### Option 3: Use CASIA (If Available)
```python
pipeline = BiometricKeyPipeline()
train, test, _ = pipeline.prepare_dataset('casia')
pipeline.train_pca_model(train, n_components=100)
```

### Option 4: Use Custom Images
```python
# Place images in data/images/
pipeline = BiometricKeyPipeline()
train, test, _ = pipeline.prepare_dataset('custom')
pipeline.train_pca_model(train, n_components=50)
```

---

## Quick Commands

### Run with ORL (Default)
```bash
python run_full_pipeline.py
```

### Run with LFW (Larger Dataset)
```bash
python run_with_lfw.py
```

### Run with All Datasets
```bash
python run_with_all_datasets.py
```

### Check Dataset Status
```bash
python download_datasets.py
```

---

## Dataset Comparison

| Dataset | Images | Subjects | Best For |
|---------|--------|----------|----------|
| **ORL** | 400 | 40 | Quick testing, demos |
| **LFW** | 13,233 | 5,749 | Better accuracy, research |
| **CASIA** | TBD | TBD | Additional variety |
| **Custom** | Your choice | Your choice | Personal projects |

---

## Recommendations

1. **For Quick Testing**: Use ORL (400 images, fast)
2. **For Better Results**: Use LFW (13,233 images, more robust)
3. **For Research**: Use LFW or combine datasets
4. **For Personal**: Add your own images to `data/images/`

---

## Notes

- LFW dataset is large - training may take longer
- ORL is perfect for quick demonstrations
- All datasets are automatically detected
- System will use ORL by default if multiple available
- You can specify which dataset to use in code

---

**All datasets are integrated and ready to use!** 🚀


