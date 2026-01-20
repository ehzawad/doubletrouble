import json
import os

# Use os.path.join for cross-platform compatibility
mapper_path = os.path.join("full_dataset", "config", "parent_mapper.json")

with open(mapper_path, 'r', encoding='utf-8') as f:
    LEVEL = json.load(f)

print(f"[OK] Loaded {len(LEVEL)} tag->category mappings from {mapper_path}")
print(f"   Unique categories: {len(set(LEVEL.values()))}")
