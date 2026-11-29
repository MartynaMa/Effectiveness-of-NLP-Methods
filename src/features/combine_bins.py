import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from config import NLP_TOOLS_DIR, BINS

# Configuration - change these values for different tools
NAME = "SEANCE"
name = "seance"

tool_dir = NLP_TOOLS_DIR / NAME
file_paths = [tool_dir / f'results_{bin_num}.csv' for bin_num in BINS]

combined_df = pd.concat([pd.read_csv(file) for file in file_paths], ignore_index=True)

combined_df.to_csv(tool_dir / f"{name}_combined_results.csv", index=False)
print(f"Combined results saved to {tool_dir / f'{name}_combined_results.csv'}")
