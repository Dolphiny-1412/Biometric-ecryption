"""
Automatic Dataset Download Script
Downloads ORL and LFW face datasets automatically.
"""

import os
import urllib.request
import zipfile
import tarfile
from pathlib import Path
import shutil


def download_file(url: str, output_path: str, description: str = ""):
    """
    Download a file from URL.
    
    Args:
        url: URL to download from
        output_path: Path to save the file
        description: Description of what's being downloaded
    """
    print(f"\nDownloading {description}...")
    print(f"  URL: {url}")
    print(f"  Saving to: {output_path}")
    
    try:
        # Create directory if needed
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Download with progress
        def show_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = min(downloaded * 100 / total_size, 100) if total_size > 0 else 0
            print(f"\r  Progress: {percent:.1f}% ({downloaded}/{total_size} bytes)", end='')
        
        urllib.request.urlretrieve(url, output_path, reporthook=show_progress)
        print("\n  [OK] Download complete!")
        return True
    except Exception as e:
        print(f"\n  [ERROR] Download failed: {e}")
        return False


def extract_zip(zip_path: str, extract_to: str):
    """Extract ZIP file."""
    print(f"\nExtracting {zip_path} to {extract_to}...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        print("  [OK] Extraction complete!")
        return True
    except Exception as e:
        print(f"  [ERROR] Extraction failed: {e}")
        return False


def extract_tar_gz(tar_path: str, extract_to: str):
    """Extract TAR.GZ file."""
    print(f"\nExtracting {tar_path} to {extract_to}...")
    try:
        with tarfile.open(tar_path, 'r:gz') as tar_ref:
            tar_ref.extractall(extract_to)
        print("  [OK] Extraction complete!")
        return True
    except Exception as e:
        print(f"  [ERROR] Extraction failed: {e}")
        return False


def download_orl_dataset():
    """Download ORL Face Dataset."""
    print("\n" + "=" * 70)
    print("Downloading ORL Face Dataset")
    print("=" * 70)
    
    # Create directory
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    downloads_dir = data_dir / "downloads"
    downloads_dir.mkdir(exist_ok=True)
    
    # ORL dataset URLs (trying multiple possible sources)
    orl_urls = [
        # Direct download link (if available)
        "https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.zip",
        # Alternative mirror
        "http://www.cl.cam.ac.uk/Research/DTG/attarchive/pub/data/att_faces.zip",
    ]
    
    zip_path = downloads_dir / "orl_faces.zip"
    extract_to = data_dir / "orl_faces"
    
    # Check if already exists
    if extract_to.exists() and any(extract_to.rglob("*.pgm")):
        print(f"[OK] ORL dataset already exists at {extract_to}")
        return True
    
    # Try to download from available URLs
    downloaded = False
    for url in orl_urls:
        print(f"\nTrying URL: {url}")
        if download_file(url, str(zip_path), "ORL dataset"):
            downloaded = True
            break
    
    if not downloaded:
        print("\n[!] Automatic download failed. Please download manually:")
        print("    1. Visit: https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html")
        print("    2. Download the dataset")
        print("    3. Extract to: data/orl_faces/")
        return False
    
    # Extract
    if zip_path.exists():
        if extract_zip(str(zip_path), str(extract_to)):
            # Clean up zip file
            zip_path.unlink()
            print(f"\n[OK] ORL dataset ready at {extract_to}")
            return True
    
    return False


def download_lfw_dataset():
    """Download LFW (Labeled Faces in the Wild) Dataset."""
    print("\n" + "=" * 70)
    print("Downloading LFW Dataset")
    print("=" * 70)
    
    # Create directory
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    downloads_dir = data_dir / "downloads"
    downloads_dir.mkdir(exist_ok=True)
    
    # LFW dataset URL
    lfw_url = "http://vis-www.cs.umass.edu/lfw/lfw.tgz"
    
    tar_path = downloads_dir / "lfw.tgz"
    extract_to = data_dir / "lfw"
    
    # Check if already exists
    if extract_to.exists() and any(extract_to.rglob("*.jpg")):
        print(f"[OK] LFW dataset already exists at {extract_to}")
        return True
    
    # Download
    print(f"\nNote: LFW dataset is large (~200MB). This may take a while...")
    if not download_file(lfw_url, str(tar_path), "LFW dataset"):
        print("\n[!] Automatic download failed. Please download manually:")
        print("    1. Visit: http://vis-www.cs.umass.edu/lfw/")
        print("    2. Download 'All images as gzipped tar file'")
        print("    3. Extract to: data/lfw/")
        return False
    
    # Extract
    if tar_path.exists():
        if extract_tar_gz(str(tar_path), str(extract_to)):
            # Clean up tar file
            tar_path.unlink()
            print(f"\n[OK] LFW dataset ready at {extract_to}")
            return True
    
    return False


def download_sample_images():
    """Create a sample dataset from online sources (if available)."""
    print("\n" + "=" * 70)
    print("Creating Sample Dataset")
    print("=" * 70)
    
    # This would require finding a free, publicly available face image dataset
    # For now, we'll just create the directory structure
    sample_dir = Path("data/images")
    sample_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"[OK] Sample directory created at {sample_dir}")
    print("    You can add your own face images here.")
    print("    Supported formats: .jpg, .jpeg, .png, .bmp, .pgm")
    
    return True


def main():
    """Main function to download all datasets."""
    print("=" * 70)
    print("Automatic Dataset Download")
    print("=" * 70)
    
    print("\nThis script will attempt to download:")
    print("  1. ORL Face Dataset (recommended, ~2MB)")
    print("  2. LFW Dataset (optional, ~200MB)")
    print("  3. Create sample directory structure")
    
    response = input("\nDo you want to proceed? (y/n): ").strip().lower()
    if response != 'y':
        print("Download cancelled.")
        return
    
    results = {}
    
    # Download ORL
    print("\n" + "=" * 70)
    response = input("Download ORL dataset? (y/n): ").strip().lower()
    if response == 'y':
        results['orl'] = download_orl_dataset()
    else:
        print("Skipping ORL dataset.")
    
    # Download LFW
    print("\n" + "=" * 70)
    response = input("Download LFW dataset? (Large file, ~200MB) (y/n): ").strip().lower()
    if response == 'y':
        results['lfw'] = download_lfw_dataset()
    else:
        print("Skipping LFW dataset.")
    
    # Create sample directory
    results['sample'] = download_sample_images()
    
    # Summary
    print("\n" + "=" * 70)
    print("Download Summary")
    print("=" * 70)
    
    for dataset, success in results.items():
        status = "[OK]" if success else "[FAILED]"
        print(f"{status} {dataset.upper()}")
    
    print("\n" + "=" * 70)
    print("Next Steps")
    print("=" * 70)
    print("\nAfter downloading, you can:")
    print("  1. Run: python download_datasets.py (to verify)")
    print("  2. Run: python run_full_pipeline.py (to use datasets)")
    print("=" * 70)


if __name__ == "__main__":
    main()


