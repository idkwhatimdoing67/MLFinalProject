import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split


# This code file is intended to be a stand-alone "diagnostic" cell.
# This will provide graphs and stats for the data to help inform preprocessing


# Get data
default_of_credit_card_clients = fetch_ucirepo(id=350)
X = default_of_credit_card_clients.data.features
y = default_of_credit_card_clients.data.targets
df_raw = pd.concat([X, y], axis=1)

# Renaming columns for clarity
column_names = {
    'X1': 'LIMIT_BAL', 'X2': 'SEX', 'X3': 'EDUCATION', 'X4': 'MARRIAGE', 'X5': 'AGE',
    'X6': 'PAY_0', 'X7': 'PAY_2', 'X8': 'PAY_3', 'X9': 'PAY_4', 'X10': 'PAY_5', 'X11': 'PAY_6',
    'X12': 'BILL_AMT1', 'X13': 'BILL_AMT2', 'X14': 'BILL_AMT3', 'X15': 'BILL_AMT4', 'X16': 'BILL_AMT5', 'X17': 'BILL_AMT6',
    'X18': 'PAY_AMT1', 'X19': 'PAY_AMT2', 'X20': 'PAY_AMT3', 'X21': 'PAY_AMT4', 'X22': 'PAY_AMT5', 'X23': 'PAY_AMT6',
    'Y': 'DEFAULT_PAYMENT_NEXT_MONTH'
}
df_raw = df_raw.rename(columns=column_names)

#Immediate Test Set Creation
#We set aside 20% of data before looking at distributions to avoid bias.
train_set, test_set = train_test_split(df_raw, test_size=0.2, random_state=42, stratify=df_raw['DEFAULT_PAYMENT_NEXT_MONTH'])

print("-- Data Structure & Info --")
print(train_set.info()) # Check types and non-null counts

print("\n-- Summary Statistics --")
print(train_set.describe()) # Check min/max and spread

print("\n-- Target Distribution (Default vs Non-Default) --")
print(train_set['DEFAULT_PAYMENT_NEXT_MONTH'].value_counts(normalize=True)) # Identify class imbalance

# Visual diagnostics
sns.set_theme(style="whitegrid")

# Check for fat tails
cols_to_plot = ['LIMIT_BAL', 'BILL_AMT1', 'PAY_AMT1', 'AGE']

fig, axes = plt.subplots(len(cols_to_plot), 2, figsize=(15, 20))

for i, col in enumerate(cols_to_plot):
    
    # Histogram to identify distributions
    sns.histplot(train_set[col], kde=True, ax=axes[i, 0], color='skyblue')
    axes[i, 0].set_title(f'Histogram & KDE of {col}')

    # Boxplot to identify outliers
    sns.boxplot(x='DEFAULT_PAYMENT_NEXT_MONTH', y=train_set[col], hue='DEFAULT_PAYMENT_NEXT_MONTH', data=train_set, ax=axes[i, 1], palette='Set2', legend=False)
    axes[i, 1].set_title(f'{col} Distribution by Default Status')

plt.tight_layout()
plt.show()

#Correlation Check 
plt.figure(figsize=(12, 8))
corr_matrix = train_set.corr()
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm')
plt.title("Correlation Matrix of Features and Target")
plt.show()