import pandas as pd

# Read the Excel file, skipping the first row which is the actual header
df = pd.read_excel('Sentiment Analysis data.xlsx', header=1)

# Now the columns should be 'comment' and 'label'
print(f"Column names: {df.columns.tolist()}")
print(f"Total rows: {len(df)}")

# Remove any rows with missing values
df = df.dropna(subset=['comment', 'label'])

# Write to txt file with format: comment + 6 spaces + label
with open('sentiment_data.txt', 'w', encoding='utf-8') as f:
    for _, row in df.iterrows():
        comment = str(row['comment']).strip()
        label = str(row['label']).strip()
        f.write(f"{comment}      {label}\n")

print(f"\nConverted {len(df)} rows to sentiment_data.txt")
print(f"\nSample lines:")
with open('sentiment_data.txt', 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i < 5:
            print(line.rstrip())
