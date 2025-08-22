# This script is responsible for dropping rows which contain empty cells

import pandas as pd

# Define the file path.
file_path = 'recipes.csv'

# Read the CSV file into a pandas DataFrame
df = pd.read_csv(file_path)

# Drop rows with any empty cells
df_cleaned = df.dropna()

# Modify the original DataFrame in place
df.dropna(inplace=True)

print(f"Cleaned DataFrame shape (rows with any empty cells removed): {df_cleaned.shape}")

# Display the first few rows of the cleaned DataFrame
print(df_cleaned.head())


# Save cleaned DataFrame to a new CSV file
df.to_csv('recipes_cleaned.csv', index=False)