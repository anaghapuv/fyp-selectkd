import os
import sys
import subprocess
from pathlib import Path

def run_cmd(cmd):
    print(f"Running: {cmd}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"Error executing: {cmd}")
        sys.exit(1)

def main():
    # Move to the fyp-selectkd root directory if run from scripts/
    script_dir = Path(__file__).parent
    root_dir = script_dir.parent
    os.chdir(root_dir)

    data_dir = root_dir / "data"
    data_dir.mkdir(exist_ok=True)

    gsm8k_path = data_dir / "gsm8k_train.jsonl"
    metamath_path = data_dir / "metamath_30k.jsonl"
    canaries_path = root_dir / "canaries" / "canaries_formatted.jsonl"
    out_path = data_dir / "train_mix.jsonl"

    print("--- Step 1: Ensure base datasets exist ---")
    if not gsm8k_path.exists():
        print("GSM8K dataset missing. Generating...")
        run_cmd(f"{sys.executable} src/prepare_gsm8k.py")
    else:
        print(f"Found {gsm8k_path}")

    if not metamath_path.exists():
        print("MetaMathQA subset missing. Generating...")
        run_cmd(f"{sys.executable} src/prepare_metamath.py --n 30000 --out data/metamath_30k.jsonl")
    else:
        print(f"Found {metamath_path}")

    if not canaries_path.exists():
        print("Formatted canaries missing. Generating them automatically...")
        run_cmd(f"{sys.executable} canaries/format_canaries.py")
    else:
        print(f"Found {canaries_path}")

    print("\n--- Step 2: Merging datasets ---")
    total_lines = 0
    with open(out_path, "w", encoding="utf-8") as outfile:
        for fpath in [gsm8k_path, metamath_path, canaries_path]:
            print(f"Appending {fpath.name}...")
            with open(fpath, "r", encoding="utf-8") as infile:
                for line in infile:
                    outfile.write(line)
                    total_lines += 1

    print(f"\n[Success] Merged dataset created at {out_path} with {total_lines} rows.")
    print("\n--- Next Steps for S ---")
    print("1. Build the cache:")
    print("   python src/cache_teacher.py --config config.yaml")
    print("2. Verify the cache:")
    print("   python src/verify_cache.py --config config.yaml")
    print("3. Run a sanity check training run:")
    print("   python src/train.py --config config_test_20.yaml --no-wandb")

if __name__ == "__main__":
    main()
