import urllib.request
import os
import zipfile
from pathlib import Path

# URL of the dataset
url = "http://box.vicos.si/borja/mastr1325_dataset/MaSTr1325_masks_512x384.zip"

# Output filename
output_file = Path(url).name

# Download to project root (parent of scripts/)
project_root = Path(__file__).resolve().parent.parent
output_path = project_root / output_file
labels_dir = project_root / "labels"

print(f"Downloading {url}")
print(f"Saving to: {output_path}")

try:
    # Download the file
    urllib.request.urlretrieve(url, output_path)
    print(f"✓ Download completed successfully!")
    print(f"File size: {os.path.getsize(output_path) / (1024**2):.2f} MB")

    # Unzip labels to project_root/labels
    labels_dir.mkdir(exist_ok=True)
    with zipfile.ZipFile(output_path, "r") as zip_ref:
        zip_ref.extractall(labels_dir)
    print(f"✓ Labels extracted to: {labels_dir}")
except Exception as e:
    print(f"✗ Error downloading file: {e}")
