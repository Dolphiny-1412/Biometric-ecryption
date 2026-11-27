"""
Dataset Download and Setup Script
Helps download and prepare face datasets for the biometric encryption project.
"""

import os
import urllib.request
import zipfile
import tarfile
from pathlib import Path
import shutil


def create_data_structure():
    """Create necessary directory structure."""
    directories = [
        "data",
        "data/orl_faces",
        "data/lfw",
        "data/images",
        "data/downloads"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print("[OK] Directory structure created")


def download_orl_instructions():
    """Print instructions for downloading ORL dataset."""
    print("\n" + "=" * 70)
    print("ORL Face Dataset Setup")
    print("=" * 70)
    print("\nThe ORL (AT&T) Face Database is available at:")
    print("https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html")
    print("\nSteps to download:")
    print("1. Visit the website above")
    print("2. Download the dataset (usually a ZIP file)")
    print("3. Extract to: data/orl_faces/")
    print("\nExpected structure:")
    print("  data/orl_faces/")
    print("    s1/")
    print("      1.pgm")
    print("      2.pgm")
    print("      ...")
    print("    s2/")
    print("    ...")
    print("\nThe dataset contains 40 subjects with 10 images each.")
    print("=" * 70)


def download_lfw_sample():
    """Attempt to download a sample of LFW dataset."""
    print("\n" + "=" * 70)
    print("LFW (Labeled Faces in the Wild) Dataset")
    print("=" * 70)
    print("\nFull LFW dataset is large (~200MB compressed).")
    print("\nOfficial download:")
    print("http://vis-www.cs.umass.edu/lfw/")
    print("\nFor a quick start, you can:")
    print("1. Download 'All images as gzipped tar file'")
    print("2. Extract to: data/lfw/")
    print("\nExpected structure:")
    print("  data/lfw/")
    print("    name1/")
    print("      image1.jpg")
    print("      ...")
    print("    name2/")
    print("    ...")
    print("=" * 70)
    
    # Try to download a small sample (if available)
    print("\nAttempting to download LFW sample...")
    try:
        # Note: This is a placeholder - actual download would need a valid URL
        print("Note: Direct download requires manual setup.")
        print("Please download from the official website.")
    except Exception as e:
        print(f"Automatic download not available: {e}")
        print("Please download manually from the official website.")


def create_sample_dataset():
    """Create instructions for using custom/sample images."""
    print("\n" + "=" * 70)
    print("Custom/Sample Dataset Setup")
    print("=" * 70)
    print("\nYou can use your own face images!")
    print("\nSteps:")
    print("1. Place face images in: data/images/")
    print("2. Supported formats: .jpg, .jpeg, .png, .bmp, .pgm")
    print("3. Organize by subject (optional):")
    print("   data/images/")
    print("     person1/")
    print("       img1.jpg")
    print("       img2.jpg")
    print("     person2/")
    print("     ...")
    print("\nOr simply place all images directly in data/images/")
    print("=" * 70)


def check_existing_datasets():
    """Check what datasets are already available."""
    print("\n" + "=" * 70)
    print("Checking Existing Datasets")
    print("=" * 70)
    
    datasets_found = []
    
    # Check ORL
    orl_path = Path("data/orl_faces")
    if orl_path.exists():
        orl_images = list(orl_path.rglob("*.pgm"))
        if len(orl_images) > 0:
            subjects = set()
            for img in orl_images:
                # Extract subject ID
                for part in img.parts:
                    if part.startswith('s') and part[1:].isdigit():
                        subjects.add(part)
            print(f"[OK] ORL dataset found: {len(orl_images)} images, {len(subjects)} subjects")
            datasets_found.append(('orl', len(orl_images), len(subjects)))
        else:
            print("[!] ORL directory exists but no images found")
    else:
        print("[!] ORL dataset not found")
    
    # Check LFW
    lfw_path = Path("data/lfw")
    if lfw_path.exists():
        lfw_images = list(lfw_path.rglob("*.jpg")) + list(lfw_path.rglob("*.png"))
        if len(lfw_images) > 0:
            subjects = set()
            for img in lfw_images:
                subjects.add(img.parent.name)
            print(f"[OK] LFW dataset found: {len(lfw_images)} images, {len(subjects)} subjects")
            datasets_found.append(('lfw', len(lfw_images), len(subjects)))
        else:
            print("[!] LFW directory exists but no images found")
    else:
        print("[!] LFW dataset not found")
    
    # Check custom
    custom_path = Path("data/images")
    if custom_path.exists():
        custom_images = list(custom_path.rglob("*.jpg")) + \
                      list(custom_path.rglob("*.jpeg")) + \
                      list(custom_path.rglob("*.png")) + \
                      list(custom_path.rglob("*.bmp"))
        if len(custom_images) > 0:
            print(f"[OK] Custom dataset found: {len(custom_images)} images")
            datasets_found.append(('custom', len(custom_images), 0))
        else:
            print("[!] Custom images directory exists but no images found")
    else:
        print("[!] Custom dataset not found")
    
    print("=" * 70)
    
    if datasets_found:
        print("\n[OK] Datasets available:")
        for name, images, subjects in datasets_found:
            if subjects > 0:
                print(f"  - {name.upper()}: {images} images, {subjects} subjects")
            else:
                print(f"  - {name.upper()}: {images} images")
        return True
    else:
        print("\n[!] No datasets found. Please download or add images.")
        return False


def main():
    """Main function to set up datasets."""
    print("=" * 70)
    print("Dataset Download and Setup Helper")
    print("=" * 70)
    
    # Create directory structure
    create_data_structure()
    
    # Check existing datasets
    has_datasets = check_existing_datasets()
    
    if not has_datasets:
        print("\n" + "=" * 70)
        print("Dataset Setup Instructions")
        print("=" * 70)
        
        # Show instructions for each dataset
        download_orl_instructions()
        download_lfw_sample()
        create_sample_dataset()
        
        print("\n" + "=" * 70)
        print("Quick Start Options")
        print("=" * 70)
        print("\nOption 1: Download ORL Dataset (Recommended)")
        print("  - Small dataset (40 subjects, 400 images)")
        print("  - Perfect for testing")
        print("  - Download from: https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html")
        
        print("\nOption 2: Use Your Own Images")
        print("  - Place face images in data/images/")
        print("  - Any format: .jpg, .png, etc.")
        print("  - System will automatically detect and use them")
        
        print("\nOption 3: Download LFW Dataset")
        print("  - Larger dataset (13,000+ images)")
        print("  - More challenging")
        print("  - Download from: http://vis-www.cs.umass.edu/lfw/")
        
        print("\n" + "=" * 70)
        print("After adding datasets, run this script again to verify.")
        print("=" * 70)
    else:
        print("\n[OK] You're ready to go! Run the pipeline:")
        print("  python run_full_pipeline.py")
        print("\nOr use the dataset in your code:")
        print("  from pipeline_end_to_end import BiometricKeyPipeline")
        print("  pipeline = BiometricKeyPipeline()")
        print("  train, test, _ = pipeline.prepare_dataset('orl')  # or 'lfw' or 'custom'")


if __name__ == "__main__":
    main()

