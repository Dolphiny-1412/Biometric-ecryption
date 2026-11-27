"""
Organize ORL dataset into correct folder structure.
"""

from pathlib import Path
import shutil

def organize_orl():
    """Move ORL subject folders into orl_faces directory."""
    data_dir = Path("data")
    orl_dir = data_dir / "orl_faces"
    
    # Create orl_faces directory
    orl_dir.mkdir(exist_ok=True)
    
    # Find all subject folders (s1, s2, ..., s40)
    moved = 0
    for folder in data_dir.iterdir():
        if folder.is_dir() and folder.name.startswith('s') and folder.name[1:].isdigit():
            # Check if it's not already in orl_faces
            if folder.parent != orl_dir:
                target = orl_dir / folder.name
                if not target.exists():
                    print(f"Moving {folder.name} to orl_faces/...")
                    shutil.move(str(folder), str(target))
                    moved += 1
                else:
                    print(f"{folder.name} already in orl_faces/, skipping...")
    
    print(f"\n[OK] Organized {moved} subject folders")
    
    # Count images
    images = list(orl_dir.rglob("*.pgm"))
    subjects = set()
    for img in images:
        for part in img.parts:
            if part.startswith('s') and part[1:].isdigit():
                subjects.add(part)
    
    print(f"[OK] ORL dataset ready: {len(images)} images, {len(subjects)} subjects")
    print(f"     Location: {orl_dir}")

if __name__ == "__main__":
    organize_orl()


