"""
Integrate all available datasets from multiple sources.
"""

import shutil
from pathlib import Path
import zipfile
import os


def integrate_external_datasets():
    """Copy and integrate datasets from external location."""
    print("=" * 70)
    print("Integrating All Available Datasets")
    print("=" * 70)
    
    # Source directory
    source_dir = Path(r"C:\Users\Youss\Desktop\College\Semester 7\Digital image processing\Biometric Encryption\data")
    target_dir = Path("data")
    target_dir.mkdir(exist_ok=True)
    
    # 1. LFW Dataset
    print("\n[1/3] Processing LFW Dataset...")
    lfw_source = source_dir / "lfw_home"
    lfw_target = target_dir / "lfw"
    
    if lfw_source.exists():
        print(f"  Found LFW dataset at: {lfw_source}")
        
        # Count images
        lfw_images = list(lfw_source.rglob("*.jpg")) + list(lfw_source.rglob("*.png"))
        print(f"  Found {len(lfw_images)} images")
        
        if len(lfw_images) > 0:
            # Copy if not already exists
            if not lfw_target.exists() or len(list(lfw_target.rglob("*.jpg"))) == 0:
                print(f"  Copying LFW dataset to {lfw_target}...")
                if lfw_target.exists():
                    shutil.rmtree(lfw_target)
                shutil.copytree(lfw_source, lfw_target)
                print(f"  [OK] LFW dataset copied: {len(lfw_images)} images")
            else:
                print(f"  [OK] LFW dataset already exists at {lfw_target}")
        else:
            print("  [!] No images found in LFW dataset")
    else:
        print("  [!] LFW dataset not found at expected location")
    
    # 2. CASIA Dataset
    print("\n[2/3] Processing CASIA Dataset...")
    casia_source = source_dir / "Casia"
    casia_target = target_dir / "casia"
    
    if casia_source.exists():
        print(f"  Found CASIA dataset at: {casia_source}")
        
        # Count images
        casia_images = list(casia_source.rglob("*.jpg")) + list(casia_source.rglob("*.png")) + \
                      list(casia_source.rglob("*.bmp"))
        print(f"  Found {len(casia_images)} images")
        
        if len(casia_images) > 0:
            # Copy if not already exists
            if not casia_target.exists() or len(list(casia_target.rglob("*.jpg"))) == 0:
                print(f"  Copying CASIA dataset to {casia_target}...")
                if casia_target.exists():
                    shutil.rmtree(casia_target)
                shutil.copytree(casia_source, casia_target)
                print(f"  [OK] CASIA dataset copied: {len(casia_images)} images")
            else:
                print(f"  [OK] CASIA dataset already exists at {casia_target}")
        else:
            print("  [!] No images found in CASIA dataset")
    else:
        print("  [!] CASIA dataset not found at expected location")
    
    # 3. Extract ZIP files if needed
    print("\n[3/3] Checking for ZIP archives...")
    
    # LFW archive
    lfw_zip = source_dir / "archive.zip"
    if lfw_zip.exists() and (not lfw_target.exists() or len(list(lfw_target.rglob("*.jpg"))) == 0):
        print(f"  Found LFW archive: {lfw_zip}")
        print("  Extracting...")
        try:
            with zipfile.ZipFile(lfw_zip, 'r') as zip_ref:
                zip_ref.extractall(target_dir)
            print("  [OK] LFW archive extracted")
        except Exception as e:
            print(f"  [FAIL] Error extracting LFW archive: {e}")
    
    # CASIA archive
    casia_zip = source_dir / "Casia.zip"
    if casia_zip.exists() and (not casia_target.exists() or len(list(casia_target.rglob("*.jpg"))) == 0):
        print(f"  Found CASIA archive: {casia_zip}")
        print("  Extracting...")
        try:
            with zipfile.ZipFile(casia_zip, 'r') as zip_ref:
                zip_ref.extractall(target_dir)
            print("  [OK] CASIA archive extracted")
        except Exception as e:
            print(f"  [FAIL] Error extracting CASIA archive: {e}")
    
    # Summary
    print("\n" + "=" * 70)
    print("Dataset Integration Summary")
    print("=" * 70)
    
    datasets = {
        'ORL': target_dir / "orl_faces",
        'LFW': target_dir / "lfw",
        'CASIA': target_dir / "casia",
        'Custom': target_dir / "images"
    }
    
    total_images = 0
    for name, path in datasets.items():
        if path.exists():
            images = list(path.rglob("*.jpg")) + list(path.rglob("*.jpeg")) + \
                    list(path.rglob("*.png")) + list(path.rglob("*.bmp")) + \
                    list(path.rglob("*.pgm"))
            count = len(images)
            total_images += count
            if count > 0:
                print(f"  [OK] {name}: {count} images at {path}")
            else:
                print(f"  [!] {name}: Directory exists but no images found")
        else:
            print(f"  [!] {name}: Not found")
    
    print(f"\n  Total images available: {total_images}")
    print("=" * 70)
    
    return total_images > 0


def update_data_loader():
    """Update data loader to support CASIA dataset."""
    print("\n" + "=" * 70)
    print("Updating Data Loader for CASIA Support")
    print("=" * 70)
    
    # Read current data loader
    loader_file = Path("utils/data_loader.py")
    content = loader_file.read_text(encoding='utf-8')
    
    # Add CASIA loader if not present
    if 'load_casia_dataset' not in content:
        casia_loader = '''
    @staticmethod
    def load_casia_dataset(dataset_path: str) -> List[Tuple[str, np.ndarray]]:
        """
        Load CASIA Face Dataset.
        
        Args:
            dataset_path: Path to CASIA dataset root directory
            
        Returns:
            List of (filepath, image) tuples
        """
        images = []
        dataset_path = Path(dataset_path)
        
        if not dataset_path.exists():
            raise ValueError(f"CASIA dataset path does not exist: {dataset_path}")
        
        # CASIA dataset structure varies, search for images
        extensions = ('.jpg', '.jpeg', '.png', '.bmp')
        for filepath in dataset_path.rglob('*'):
            if filepath.suffix.lower() in extensions:
                image = cv2.imread(str(filepath))
                if image is not None:
                    images.append((str(filepath), image))
        
        return images
'''
        
        # Insert before the organize_by_subject method
        insert_pos = content.find('    @staticmethod\n    def organize_by_subject')
        if insert_pos > 0:
            content = content[:insert_pos] + casia_loader + '\n    ' + content[insert_pos:]
            loader_file.write_text(content, encoding='utf-8')
            print("  [OK] CASIA loader added to data_loader.py")
        else:
            print("  [!] Could not find insertion point in data_loader.py")
    else:
        print("  [OK] CASIA loader already exists")


if __name__ == "__main__":
    success = integrate_external_datasets()
    update_data_loader()
    
    if success:
        print("\n[OK] All datasets integrated successfully!")
        print("\nYou can now use:")
        print("  - ORL: 'orl'")
        print("  - LFW: 'lfw'")
        print("  - CASIA: 'casia' (if available)")
        print("  - Custom: 'custom'")
    else:
        print("\n[!] No datasets found. Please check the source directory.")


