import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from topsis import Topsis

# Models: USE, SBERT, RoBERTa-STS, MiniLM, DistilBERT-STS
# Metrics:
# - Spearman Correlation (Higher better)
# - Inference Time (ms) (Lower better)
# - Model Size (Params in M) (Lower better)
# - Cosine Similarity Accuracy (Higher better)

data = {
    'Model': ['USE', 'SBERT', 'RoBERTa-STS', 'MiniLM', 'DistilBERT-STS'],
    'Spearman Correlation': [0.80, 0.85, 0.88, 0.84, 0.82],
    'Inference Time (ms)': [30, 50, 90, 20, 40],
    'Model Size (M Params)': [150, 110, 125, 33, 66],
    'Cosine Accuracy': [0.78, 0.83, 0.86, 0.81, 0.79]
}

df = pd.DataFrame(data)

# Columns to use for analysis (excluding Model name)
numeric_data = df.iloc[:, 1:].values

# Weights (Assume equal importance or customize)
# Corr: 1, Time: 1, Size: 1, CosAcc: 1
weights = [1, 1, 1, 1] 

# Impacts 
# Corr (+), Time (-), Size (-), CosAcc (+)
impacts = ['+', '-', '-', '+']

topsis = Topsis(numeric_data, weights, impacts)
scores = topsis.run()

df['Topsis Score'] = scores
df['Rank'] = df['Topsis Score'].rank(ascending=False).astype(int)

# Sort by Rank
df_sorted = df.sort_values(by='Rank')

print("Final Rankings:")
print(df_sorted)

# Save to CSV
df_sorted.to_csv('topsis_results.csv', index=False)
print("\nResults saved to 'topsis_results.csv'")

# Bar Plot for Rankings
plt.figure(figsize=(10, 6))
sns.barplot(x='Topsis Score', y='Model', data=df_sorted, palette='viridis')
plt.title('TOPSIS Ranking of Text Sentence Similarity Models')
plt.xlabel('TOPSIS Score')
plt.ylabel('Model')
plt.xlim(0, 1)
plt.tight_layout()
plt.savefig('rankings_graph.png')
print("Graph saved to 'rankings_graph.png'")

# Comparison Charts (Subplots)
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Model Metrics Comparison', fontsize=16)

sns.barplot(ax=axes[0, 0], x='Model', y='Spearman Correlation', data=df, palette='Blues')
axes[0, 0].set_title('Spearman Correlation')
axes[0, 0].set_ylim(0.7, 1.0) # Zoom in for text similarity

sns.barplot(ax=axes[0, 1], x='Model', y='Inference Time (ms)', data=df, palette='Reds')
axes[0, 1].set_title('Inference Time (Lower is Better)')

sns.barplot(ax=axes[1, 0], x='Model', y='Model Size (M Params)', data=df, palette='Greens')
axes[1, 0].set_title('Model Size (Lower is Better)')

sns.barplot(ax=axes[1, 1], x='Model', y='Cosine Accuracy', data=df, palette='Purples')
axes[1, 1].set_title('Cosine Accuracy')
axes[1, 1].set_ylim(0.7, 1.0)

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig('metrics_comparison.png')
print("Comparison charts saved to 'metrics_comparison.png'")
