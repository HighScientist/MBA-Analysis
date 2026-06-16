"""Gera figuras de análise exploratória dos dados curados."""

import sys
import matplotlib.pyplot as plt
import pandas as pd

df = pd.read_csv("data/interim/egfr_curated.csv")

plt.figure(figsize=(10, 5))
plt.hist(df["pIC50"], bins=30, edgecolor="black", alpha=0.7)
plt.xlabel("pIC50 (−log₁₀ IC50 nM)")
plt.ylabel("Frequência")
plt.title("Distribuição de potência dos inibidores de EGFR")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("reports/figures/pic50_distribution.png", dpi=300, bbox_inches="tight")
print(f"Salvo: reports/figures/pic50_distribution.png")

plt.figure(figsize=(8, 5))
counts = df["active"].value_counts()
labels = ["Inativos", "Ativos"]
plt.bar(labels, counts, color=["#d62728", "#2ca02c"], edgecolor="black", alpha=0.7)
plt.ylabel("Contagem")
plt.title(f"Balanceamento de classes (N={len(df)})")
for i, v in enumerate(counts):
    plt.text(i, v + 10, f"{v}\n({100*v/len(df):.1f}%)", ha="center")
plt.tight_layout()
plt.savefig("reports/figures/class_balance.png", dpi=300, bbox_inches="tight")
print(f"Salvo: reports/figures/class_balance.png")

print(f"\nResumo dos dados curados:")
print(f"  Total: {len(df)} compostos")
print(f"  Ativos: {(df['active']==1).sum()} ({100*(df['active']==1).sum()/len(df):.1f}%)")
print(f"  Inativos: {(df['active']==0).sum()} ({100*(df['active']==0).sum()/len(df):.1f}%)")
print(f"  pIC50 range: [{df['pIC50'].min():.2f}, {df['pIC50'].max():.2f}]")
