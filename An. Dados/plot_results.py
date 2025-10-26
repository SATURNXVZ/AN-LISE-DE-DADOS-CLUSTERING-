import pandas as pd
import matplotlib.pyplot as plt

# Carrega o arquivo CSV com os resultados
df = pd.read_csv("clustering_results_full.csv")

# Remove linhas sem valor de silhouette (caso o DBSCAN tenha dado vazio)
df = df.dropna(subset=["silhouette"])

# Agrupa a média de cada métrica por algoritmo
grouped = df.groupby("algorithm").agg({
    "silhouette": "mean",
    "calinski": "mean",
    "davies": "mean"
}).reset_index()

# ====== Gráfico 1: Silhouette por algoritmo ======
plt.figure(figsize=(10, 6))
plt.bar(grouped["algorithm"], grouped["silhouette"], color="skyblue")
plt.title("Média do Índice Silhouette por Algoritmo")
plt.ylabel("Silhouette Score")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ====== Gráfico 2: Calinski-Harabasz por algoritmo ======
plt.figure(figsize=(10, 6))
plt.bar(grouped["algorithm"], grouped["calinski"], color="orange")
plt.title("Média do Índice Calinski-Harabasz por Algoritmo")
plt.ylabel("Calinski-Harabasz Score")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ====== Gráfico 3: Davies-Bouldin por algoritmo ======
plt.figure(figsize=(10, 6))
plt.bar(grouped["algorithm"], grouped["davies"], color="lightgreen")
plt.title("Média do Índice Davies-Bouldin por Algoritmo (menor é melhor)")
plt.ylabel("Davies-Bouldin Score")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ====== Gráfico 4: Comparando número de clusters dentro de cada algoritmo ======
plt.figure(figsize=(10, 6))
for alg in df["algorithm"].unique():
    subset = df[df["algorithm"] == alg]
    plt.plot(subset["n_clusters"], subset["silhouette"], marker="o", label=alg)

plt.title("Silhouette por Número de Clusters (KMeans, Agglomerative, etc.)")
plt.xlabel("Número de Clusters")
plt.ylabel("Silhouette Score")
plt.legend()
plt.tight_layout()
plt.show()
