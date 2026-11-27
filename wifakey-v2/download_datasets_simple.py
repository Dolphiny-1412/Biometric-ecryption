"""
Simplified Dataset Download - Direct Download Attempts
Tries to download datasets from known URLs.
"""

import urllib.request
import zipfile
import tarfile
from pathlib import Path
import sys


def download_orl_simple():
    """Simple ORL download attempt."""
    print("Attempting to download ORL dataset...")
    
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    orl_dir = data_dir / "orl_faces"
    
    # Check if already exists
    if orl_dir.exists() and any(orl_dir.rglob("*.pgm")):
        print(f"[OK] ORL dataset already exists")
        return True
    
    # Try common download URLs
    urls = [
        "http://www.cl.cam.ac.uk/Research/DTG/attarchive/pub/data/att_faces.zip",
    ]
    
    zip_file = data_dir / "orl_temp.zip"
    
    for url in urls:
        try:
            print(f"Trying: {url}")
            print("Downloading... (this may take a moment)")
            urllib.request.urlretrieve(url, zip_file)
            
            # Extract
            print("Extracting...")
            with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                zip_ref.extractall(data_dir)
            
            # Move/rename if needed
            # ORL dataset might extract to different folder names
            for folder in data_dir.iterdir():
                if folder.is_dir() and any(folder.rglob("*.pgm")):
                    if folder.name != "orl_faces":
                        folder.rename(orl_dir)
                    break
            
            # Clean up
            if zip_file.exists():
                zip_file.unlink()
            
            print(f"[OK] ORL dataset downloaded to {orl_dir}")
            return True
            
        except Exception as e:
            print(f"[!] Failed: {e}")
            if zip_file.exists():
                zip_file.unlink()
            continue
    
    print("\n[!] Automatic download failed.")
    print("Please download manually from:")
    print("https://www.cl.cam.ac.uk/research/dtg/attarchive/facedatabase.html")
    print("\nThen extract to: data/orl_faces/")
    return False


def main():
    """Main download function."""
    print("=" * 70)
    print("Simple Dataset Download")
    print("=" * 70)
    
    # Download ORL
    success = download_orl_simple()
    
    if success:
        print("\n[OK] Dataset ready! You can now run:")
        print("  python run_full_pipeline.py")
    else:
        print("\n[!] Please download datasets manually.")
        print("Run 'python download_datasets.py' for instructions.")


if __name__ == "__main__":
    main()


