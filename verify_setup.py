"""
Quick verification script to check if all dependencies are available.
Run this before training to ensure everything is set up correctly.
"""

import sys

def check_import(module_name, package_name=None):
    """Check if a module can be imported."""
    if package_name is None:
        package_name = module_name
    
    try:
        __import__(module_name)
        print(f"✅ {package_name}")
        return True
    except ImportError:
        print(f"❌ {package_name} - NOT INSTALLED")
        return False

def main():
    print("Checking dependencies...")
    print("=" * 50)
    
    dependencies = [
        ("torch", "PyTorch"),
        ("torchvision", "Torchvision"),
        ("cv2", "OpenCV"),
        ("numpy", "NumPy"),
        ("matplotlib", "Matplotlib"),
        ("sklearn", "Scikit-learn"),
        ("pandas", "Pandas"),
        ("tqdm", "tqdm"),
        ("Crypto.Hash", "PyCryptodome"),
    ]
    
    results = []
    for module, name in dependencies:
        results.append(check_import(module, name))
    
    print("=" * 50)
    
    if all(results):
        print("\n✅ All dependencies are installed!")
        print("You can now run: python run_all.py")
    else:
        print("\n❌ Some dependencies are missing.")
        print("Please install them with: pip install -r requirements.txt")
        sys.exit(1)

if __name__ == "__main__":
    main()

