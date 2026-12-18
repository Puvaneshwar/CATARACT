import os
import sys
import zipfile
import datetime

def make_snapshot(phase_name):
    os.makedirs("snapshots", exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_path = os.path.join("snapshots", f"{phase_name}_{ts}.zip")
    
    exclude_dirs = {".venv", "snapshots", "dataset", "dataset_cropped", ".git"}
    
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk("."):
            dirs[:] = [d for d in dirs if d not in exclude_dirs and not d.startswith("dataset")]
            for file in files:
                filepath = os.path.join(root, file)
                relpath = os.path.relpath(filepath, ".")
                if relpath.startswith("snapshots") or relpath.startswith(".venv") or relpath.startswith("dataset"):
                    continue
                zf.write(filepath, relpath)
                
    print(f"[SNAPSHOT] Created {zip_path} ({os.path.getsize(zip_path) / 1024:.1f} KB)")
    return zip_path

if __name__ == "__main__":
    phase = sys.argv[1] if len(sys.argv) > 1 else "manual"
    make_snapshot(phase)
