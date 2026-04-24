#!/usr/bin/env python
"""Setup script to prepare the project for training and inference."""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from scripts.generate_sample_data import generate_sample_data
from src.common.paths import get_project_root, get_data_dir, get_artifacts_dir


def setup() -> None:
    """Run project setup."""
    print("=" * 60)
    print("Support Ticket Router - Project Setup")
    print("=" * 60)
    
    # Create directories
    print("\n✓ Creating directories...")
    data_dir = get_data_dir()
    artifacts_dir = get_artifacts_dir()
    print(f"  - Data directory: {data_dir}")
    print(f"  - Artifacts directory: {artifacts_dir}")
    
    # Check for dataset
    dataset_path = data_dir / "tickets.csv"
    if dataset_path.exists():
        print(f"\n✓ Dataset found: {dataset_path}")
    else:
        print(f"\n⚠ Dataset not found. Generating sample data...")
        generate_sample_data(dataset_path)
    
    print("\n" + "=" * 60)
    print("Setup complete!")
    print("\nNext steps:")
    print("  1. Train model: python -m src.training.train")
    print("  2. Start API:   uvicorn src.app.main:app --reload")
    print("=" * 60)


if __name__ == "__main__":
    setup()
