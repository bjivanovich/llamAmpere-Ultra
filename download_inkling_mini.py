"""
Download script for Inkling 2 Mini (UD-Q4_K_XL), Vision Projector (mmproj-BF16),
and official DSpark speculative drafter (mtp.safetensors) to D:\\models.
"""

import os
import sys
import time

os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

try:
    from huggingface_hub import hf_hub_download, get_token
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "huggingface_hub"])
    from huggingface_hub import hf_hub_download, get_token

TARGET_DIR = r"D:\models"
DOWNLOADS = [
    {
        "repo_id": "unsloth/Inkling-2-Mini-GGUF",
        "filename": "Inkling-2-Mini-UD-Q4_K_XL.gguf",
        "desc": "Inkling 2 Mini 26B Looped MoE GGUF (NVFP4 experts, UD-Q4_K_XL)"
    },
    {
        "repo_id": "unsloth/Inkling-2-Mini-GGUF",
        "filename": "mmproj-BF16.gguf",
        "desc": "Inkling 2 Vision Projector (BF16)"
    },
    {
        "repo_id": "thinkingmachines/Inkling-2-Mini",
        "filename": "mtp.safetensors",
        "desc": "Official Thinking Machines DSpark Speculative Drafter"
    }
]

def main():
    print("=" * 75)
    print("  Inkling 2 Mini Model Downloader (RTX 3090 / Ampere Optimized)")
    print(f"  Target Directory: {TARGET_DIR}")
    print("=" * 75)

    os.makedirs(TARGET_DIR, exist_ok=True)
    token = get_token()
    print(f"HuggingFace Token: {'Authenticated' if token else 'Public access'}\n")

    for item in DOWNLOADS:
        repo = item["repo_id"]
        fname = item["filename"]
        desc = item["desc"]
        dest = os.path.join(TARGET_DIR, fname)

        if os.path.exists(dest):
            sz_gb = os.path.getsize(dest) / (1024**3)
            print(f"[FOUND] {fname} already exists ({sz_gb:.2f} GB). Skipping download.")
            continue

        print(f"[DOWNLOADING] {desc}")
        print(f"  Repo: {repo}")
        print(f"  File: {fname}")
        sys.stdout.flush()

        t0 = time.time()
        try:
            path = hf_hub_download(
                repo_id=repo,
                filename=fname,
                local_dir=TARGET_DIR,
                local_dir_use_symlinks=False,
                token=token
            )
            elapsed = time.time() - t0
            sz_gb = os.path.getsize(path) / (1024**3)
            print(f"  [DONE] Saved to {path} ({sz_gb:.2f} GB) in {elapsed:.1f}s\n")
        except Exception as e:
            print(f"  [ERROR] Download failed: {e}\n")

    print("=" * 75)
    print("All Inkling 2 Mini model files are ready in " + TARGET_DIR)
    print("=" * 75)

if __name__ == "__main__":
    main()
