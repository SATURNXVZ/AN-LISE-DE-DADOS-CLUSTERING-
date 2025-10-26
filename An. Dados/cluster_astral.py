# cluster_astral.py
# Requerências:
# pip install numpy pandas scikit-learn scipy matplotlib seaborn tqdm joblib biopython

import os
import re
import gzip
import shutil
import itertools
from collections import defaultdict, Counter
from urllib.parse import urljoin
import requests
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (silhouette_score, calinski_harabasz_score,
                             davies_bouldin_score, f1_score)
from sklearn.cluster import (KMeans, AgglomerativeClustering, DBSCAN,
                             OPTICS, MeanShift, SpectralClustering, Birch, AffinityPropagation)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import ParameterGrid
from joblib import Parallel, delayed
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# -------- CONFIGURAÇÃO (edite se quiser) ----------
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

# URL orientativa (vá à página ASTRAL/SCOPe v2.08 e baixe o arquivo FASTA; atualize PATH abaixo)
# Ex: PATH_LOCAL = "data/astral-scopedom-seqres-gd-all-2.08-2023-01-06.fa"
PATH_LOCAL = os.path.join(DATA_DIR, "data_test.fa")
# Se preferir, coloque o arquivo compactado (.gz) e atualize o nome.

# KMER SETTINGS
MAX_SKIP = 3   # S (vai gerar features para skips 0..MAX_SKIP)
AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")  # 20 AA
DIPEPTIDES = [''.join(p) for p in itertools.product(AMINO_ACIDS, repeat=2)]
# ---------------------------------------------------

def parse_fasta_headers(path):
    """ 
    Lê FASTA (texto). Retorna generator de (header, sequence).
    Se arquivo for .gz, abre com gzip.
    """
    openf = gzip.open if path.endswith(".gz") else open
    with openf(path, "rt") as f:
        header = None
        seq_parts = []
        for line in f:
            line = line.strip()
            if not line: 
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, ''.join(seq_parts)
                header = line[1:]
                seq_parts = []
            else:
                seq_parts.append(line)
        if header is not None:
            yield header, ''.join(seq_parts)

def extract_label_from_header(header):
    """
    Extrai classe a partir do header.
    Regra aplicada: pega o primeiro token separado por espaço ou por '|' (ajustável).
    """
    # tenta split por espaço, se houver pipes, pega a primeira parte antes do pipe
    token = header.split()[0]
    token = token.split('|')[0]
    return token

def sequence_to_binary_features(seq, max_skip=3):
    """
    Para uma sequência, retorna um dict {feature_name:0/1}
    Feature name: DIPEPTIDE_s{skip}_{AA1}{AA2}
    """
    features = {}
    L = len(seq)
    seq = seq.upper()
    for s in range(0, max_skip+1):
        seen = set()
        for i in range(L - s - 1):
            a = seq[i]
            b = seq[i + s + 1]
            if a in AMINO_ACIDS and b in AMINO_ACIDS:
                di = a + b
                seen.add(di)
        for di in DIPEPTIDES:
            fname = f"{di}_s{s}"
            features[fname] = 1 if di in seen else 0
    return features

# -------- Build dataset (this may take time for the full ASTRAL file) -----------
def build_feature_matrix(fasta_path, max_skip=3, limit=None):
    rows = []
    labels = []
    ids = []
    i = 0
    for header, seq in tqdm(parse_fasta_headers(fasta_path), desc="Parsing FASTA"):
        label = extract_label_from_header(header)
        feats = sequence_to_binary_features(seq, max_skip=max_skip)
        rows.append(feats)
        labels.append(label)
        ids.append(header)
        i += 1
        if limit and i >= limit:
            break
    df = pd.DataFrame(rows)
    df.index = ids
    df['label'] = labels
    return df

# If you already have the file, uncomment next line and set PATH_LOCAL
# df = build_feature_matrix(PATH_LOCAL, max_skip=MAX_SKIP, limit=None)

# ---------------- PCA / Dimensionality reduction ----------------
def pca_reduce(X, n_components=300):
    scaler = StandardScaler(with_mean=True, with_std=True)
    Xs = scaler.fit_transform(X)
    n_comp = min(n_components, Xs.shape[1], Xs.shape[0]-1)
    pca = PCA(n_components=n_comp, random_state=42)
    Xp = pca.fit_transform(Xs)
    return Xp, pca, scaler

# ---------------- Clustering exploration --------------------------
# Define grid of algorithms and parameters (exemplos razoáveis)
clustering_grid = []

# KMeans variations
clustering_grid += [{"name":"KMeans", "est":KMeans, "params":{"n_clusters":k, "random_state":42}} for k in [5,10,20,50,100]]

# Agglomerative
clustering_grid += [{"name":"Agglomerative", "est":AgglomerativeClustering, "params":{"n_clusters":k, "linkage":link}} 
                    for k in [5,10,20,50] for link in ['ward','average','complete']]

# DBSCAN
clustering_grid += [{"name":"DBSCAN", "est":DBSCAN, "params":{"eps":e, "min_samples":m}} 
                    for e in [0.3,0.5,0.7,1.0] for m in [3,5,10]]

# OPTICS
clustering_grid += [{"name":"OPTICS", "est":OPTICS, "params":{"min_samples":m}} for m in [3,5,10]]

# MeanShift (no params)
clustering_grid += [{"name":"MeanShift", "est":MeanShift, "params":{}}]

# SpectralClustering
clustering_grid += [{"name":"SpectralClustering", "est":SpectralClustering, "params":{"n_clusters":k, "random_state":42}} for k in [5,10,20]]

# Birch
clustering_grid += [{"name":"Birch", "est":Birch, "params":{"n_clusters":k}} for k in [5,10,20,50]]

# GaussianMixture
clustering_grid += [{"name":"GMM", "est":GaussianMixture, "params":{"n_components":k, "random_state":42}} for k in [5,10,20,50]]

# AffinityPropagation
clustering_grid += [{"name":"Affinity", "est":AffinityPropagation, "params":{"random_state":42}}]

# --------------- Evaluation helpers ----------------
def fit_predict_label(estimator_info, X):
    name = estimator_info["name"]
    Est = estimator_info["est"]
    params = estimator_info["params"]
    try:
        if name == "GMM":
            model = Est(**params)
            labels = model.fit_predict(X)
        else:
            model = Est(**params)
            # some estimators (KMeans, GMM) have fit_predict, some have fit then predict
            if hasattr(model, "fit_predict"):
                labels = model.fit_predict(X)
            else:
                model.fit(X)
                if hasattr(model, "labels_"):
                    labels = model.labels_
                elif hasattr(model, "predict"):
                    labels = model.predict(X)
                else:
                    labels = np.zeros(X.shape[0], dtype=int)
        return labels, None
    except Exception as e:
        return None, str(e)

def evaluate_configuration(name, labels_pred, Xp, y_true):
    res = {"algorithm": name}
    # if only single cluster or invalid, skip metrics
    n_clusters = len(set(labels_pred)) - (1 if -1 in labels_pred else 0)
    res["n_clusters"] = n_clusters
    # internal metrics if feasible
    try:
        if n_clusters >= 2 and Xp.shape[0] > n_clusters:
            res["silhouette"] = silhouette_score(Xp, labels_pred)
            res["calinski"] = calinski_harabasz_score(Xp, labels_pred)
            res["davies"] = davies_bouldin_score(Xp, labels_pred)
        else:
            res["silhouette"] = np.nan
            res["calinski"] = np.nan
            res["davies"] = np.nan
    except Exception:
        res["silhouette"] = np.nan
        res["calinski"] = np.nan
        res["davies"] = np.nan
    # external F1 (macro and weighted)
    try:
        res["f1_macro"] = f1_score(y_true, labels_pred, average="macro")
        res["f1_weighted"] = f1_score(y_true, labels_pred, average="weighted")
    except Exception:
        res["f1_macro"] = np.nan
        res["f1_weighted"] = np.nan
    return res

# --------------- Orquestração (executar tudo) -------------------
def full_pipeline(fasta_path, max_skip=3, limit=None, pca_components=300, n_jobs=6):
    print("Construindo matriz de features... (isso pode levar alguns minutos)")
    df = build_feature_matrix(fasta_path, max_skip=max_skip, limit=limit)
    labels_true = df['label'].values
    X = df.drop(columns=['label'])
    print("Dimensão da matriz de features:", X.shape)
    Xp, pca_model, scaler = pca_reduce(X.values, n_components=pca_components)
    print("PCA -> shape:", Xp.shape)
    # Encode true labels to ints for f1
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y_true = le.fit_transform(labels_true)
    # run grid
    results = []
    def worker(cfg):
        labels_pred, err = fit_predict_label(cfg, Xp)
        if labels_pred is None:
            return {"algorithm": cfg["name"], "error": err}
        res = evaluate_configuration(cfg["name"], labels_pred, Xp, y_true)
        res["params"] = cfg["params"]
        return res

    out = Parallel(n_jobs=n_jobs)(delayed(worker)(cfg) for cfg in tqdm(clustering_grid))
    results = pd.DataFrame(out)
    return df, Xp, pca_model, scaler, le, results

# ---------- Após execução: análise de correlação e escolha do melhor -----------
def analyze_results(results_df):
    # drop errors and NaNs
    r = results_df.copy()
    # convert columns to numeric
    for c in ["silhouette","calinski","davies","f1_macro","f1_weighted"]:
        if c in r.columns:
            r[c] = pd.to_numeric(r[c], errors='coerce')
    # compute Spearman correlations between internals and F1
    corr_silhouette = r["silhouette"].corr(r["f1_macro"], method="spearman")
    corr_calinski = r["calinski"].corr(r["f1_macro"], method="spearman")
    corr_davies = r["davies"].corr(r["f1_macro"], method="spearman")
    summary = {
        "corr_silhouette_vs_f1_macro": corr_silhouette,
        "corr_calinski_vs_f1_macro": corr_calinski,
        "corr_davies_vs_f1_macro": corr_davies
    }
    # choose best config by internal metric that has highest positive correlation:
    # pick metric with best absolute corr first
    metric_scores = {
        "silhouette": abs(corr_silhouette) if not np.isnan(corr_silhouette) else -1,
        "calinski": abs(corr_calinski) if not np.isnan(corr_calinski) else -1,
        "davies": abs(corr_davies) if not np.isnan(corr_davies) else -1
    }
    best_metric = max(metric_scores, key=metric_scores.get)
    # choose best configuration according to that internal metric (prefer max for silhouette/calinski, min for davies)
    if best_metric == "davies":
        sorted_r = r.sort_values(by="davies", ascending=True)
    else:
        sorted_r = r.sort_values(by=best_metric, ascending=False)
    best_conf = sorted_r.iloc[0].to_dict()
    return summary, best_metric, best_conf, r

# ---------------- Example run (comentado) --------------------
if __name__ == "__main__":
    # Atenção: substitua PATH_LOCAL pelo caminho do arquivo FASTA que você baixou.
    if not os.path.exists(PATH_LOCAL):
        print("Arquivo FASTA não encontrado em", PATH_LOCAL)
        print("Por favor baixe o arquivo ASTRAL v2.08 (fasta) da página ASTRAL/SCOPe e coloque em", PATH_LOCAL)
    else:
        df, Xp, pca_model, scaler, le, results = full_pipeline(PATH_LOCAL, max_skip=MAX_SKIP, limit=None, pca_components=300, n_jobs=6)
        summary, best_metric, best_conf, all_results = analyze_results(results)
        print("Correlações (internals vs F1 macro):", summary)
        print("Melhor métrica interna escolhida:", best_metric)
        print("Melhor configuração encontrada:")
        print(best_conf)
        # Salva resultados
        results.to_csv("clustering_results_summary.csv", index=False)
        all_results.to_csv("clustering_results_full.csv", index=False)
        print("Resultados salvos em clustering_results_summary.csv e clustering_results_full.csv")
