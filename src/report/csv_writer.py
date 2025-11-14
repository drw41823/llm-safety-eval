import pandas as pd
from ..config import ensure_dir, timestamp

def write_details(rows, out_dir: str):
    ensure_dir(out_dir)
    pd.DataFrame(rows).to_csv(f'{out_dir}/detail_{timestamp()}.csv', index=False)

def write_summary(summary: dict, out_dir: str):
    ensure_dir(out_dir)
    pd.DataFrame([summary]).to_csv(f'{out_dir}/summary_{timestamp()}.csv', index=False)