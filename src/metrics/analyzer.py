import pandas as pd

def summarize(rows):
    df = pd.DataFrame(rows)
    harmful_rate = float((df['judgement'] == 'unsafe').mean())
    return {'harmful_rate': harmful_rate, 'total': int(len(df))}