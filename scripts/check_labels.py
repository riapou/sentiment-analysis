import pandas as pd

# Read the converted txt file to verify
df = pd.read_csv('sentiment_data.txt', sep='      ', header=None, names=['comment', 'label'], engine='python')

print(f"Total rows: {len(df)}")
print(f"\nLabel distribution:")
print(df['label'].value_counts().sort_index())

print(f"\nFirst 10 lines:")
with open('sentiment_data.txt', 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i < 10:
            print(line.rstrip())
