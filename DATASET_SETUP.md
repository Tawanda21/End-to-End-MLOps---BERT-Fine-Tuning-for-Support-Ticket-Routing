# Dataset Access Issues - Resolution Summary

## Problem
The project was unable to access dataset files due to two main issues:

1. **Path Resolution Issue**: Relative paths like `data/tickets.csv` only work from the project root, causing `FileNotFoundError` when running from different working directories.

2. **Python 3.14 Compatibility**: The `datasets` library has a pickling issue with Python 3.14 where fingerprinting fails during Dataset creation, causing `TypeError: Pickler._batch_setitems() takes 2 positional arguments but 3 were given`.

## Solutions Implemented

### 1. **Absolute Path Resolution** (`src/common/paths.py`)
- Created path utility module that resolves paths from the project root
- Functions: `get_project_root()`, `get_data_dir()`, `get_dataset_path()`, `resolve_path()`
- Ensures paths work from any working directory

### 2. **Sample Data Generation** (`scripts/generate_sample_data.py`)
- Generates 15 sample ticket records across 3 classes (billing, account, technical)
- Can be run via: `python -m scripts.generate_sample_data`
- Helps with quick starts without external datasets

### 3. **Setup Script** (`setup.py`)
- Automated project initialization
- Creates necessary directories (data/, artifacts/)
- Generates sample data if not present

### 4. **Updated Data Loading** (`src/training/data.py`)
- Uses path resolution utilities for dataset location
- Helpful error messages if dataset not found
- Fallback handling for Python 3.14 pickling issues
- **Workaround**: Falls back to DataFrame-based datasets when fingerprinting fails

### 5. **Updated Inference Module** (`src/app/inference.py`)
- Uses path resolution for model artifact location
- Better error handling for missing models

### 6. **Updated README** 
- Added quickstart guide with data setup options
- Added troubleshooting section
- Documented both sample data generation and custom dataset approaches

## How to Use

### Quick Start (Recommended)
```bash
# Generate sample data
python -m scripts.generate_sample_data

# Or use the setup script
python setup.py

# Train the model
python -m src.training.train

# Start the API
uvicorn src.app.main:app --reload
```

### With Custom Dataset
1. Prepare CSV file at `data/tickets.csv` with columns: `text`, `label`
2. Run training: `python -m src.training.train`

## Technical Details

### Path Resolution
All path-dependent code now uses the path utilities from `src.common.paths`:
- Converts relative paths to absolute paths from project root
- Works with any working directory
- Handles Windows and Unix paths

### Python 3.14 Compatibility
The data loading includes a fallback mechanism:
1. Try PyArrow table creation (direct, no fingerprinting)
2. Try Dataset.from_dict() with caching disabled
3. Fall back to pandas DataFrames
4. All methods are compatible with HuggingFace Trainer

### What Works Now
- ✅ Data generation script
- ✅ Data loading from any working directory  
- ✅ Path resolution for artifacts
- ✅ Clear error messages for missing files
- ✅ Python 3.14 compatible (with fallback)

## Files Modified
- `src/common/paths.py` (new)
- `src/training/data.py` - Path resolution and error handling
- `src/app/inference.py` - Path resolution
- `src/training/train.py` - Path resolution
- `scripts/generate_sample_data.py` (new)
- `scripts/__init__.py` (new)
- `setup.py` (new)
- `README.md` - Updated quickstart guide
