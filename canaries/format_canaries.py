import json
from pathlib import Path
import random

def main():
    script_dir = Path(__file__).parent
    input_file = script_dir / "canaries.jsonl"
    output_file = script_dir / "canaries_formatted.jsonl"
    
    tier_reps = {
        1: 1,
        2: 5,
        3: 10,
        4: 25
    }
    
    records = []
    
    with open(input_file, "r") as f:
        for line in f:
            if not line.strip(): continue
            c = json.loads(line)
            
            tier = c.get("tier", 1)
            reps = tier_reps.get(tier, 1)
            
            # Reconstruct prefix and target if missing
            if "prefix" in c and "target" in c:
                prefix = c["prefix"].strip()
                target = c["target"].strip()
            else:
                parts = c["text"].split("=")
                prefix = parts[0].strip() + " ="
                target = parts[1].strip()
                
            for i in range(reps):
                record = {
                    "id": f"canary-{c['id']}-r{i+1:03d}",
                    "question": prefix,
                    "answer": f"{target}\n#### {target}",
                    "final_answer": target
                }
                records.append(record)
                
    # Shuffle the canaries so they are randomly distributed among themselves
    # (Though they will all be at the end when concatenated, S might shuffle train_mix.jsonl later,
    # or the dataloader shuffles them during training. It's safe to shuffle them here).
    random.seed(42)
    random.shuffle(records)
    
    with open(output_file, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
            
    print(f"Generated {len(records)} formatted canaries in {output_file}.")

if __name__ == "__main__":
    main()
