"""
Implementação de uma Árvore de Decisão
-----------------------------------------------------
Dataset: Canine Wellness Classification (10k registros)
Fonte: https://www.kaggle.com/datasets/aaronisomaisom3/canine-wellness-dataset-synthetic-10k-samples
"""

import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt


# ==============================================================
# 1. Funções utilitárias
# ==============================================================


def entropy(y):
    """Calcula a entropia de um vetor de classes binárias."""
    classes, counts = np.unique(y, return_counts=True)
    probs = counts / counts.sum()
    return -np.sum(probs * np.log2(probs))


def information_gain(X_col, y, threshold):
    """Calcula o ganho de informação ao dividir X_col pelo threshold."""
    left_mask = X_col <= threshold
    right_mask = X_col > threshold
    if len(y[left_mask]) == 0 or len(y[right_mask]) == 0:
        return 0
    H_total = entropy(y)
    H_left = entropy(y[left_mask])
    H_right = entropy(y[right_mask])
    w_left = len(y[left_mask]) / len(y)
    w_right = len(y[right_mask]) / len(y)
    IG = H_total - (w_left * H_left + w_right * H_right)
    return IG


# ==============================================================
# 2. Implementação da árvore
# ==============================================================


class DecisionTree:
    """Implementação recursiva de uma Árvore de Decisão binária."""

    def __init__(self, max_depth=5):
        self.max_depth = max_depth
        self.tree = None
        self.nodes_count = 0

    def fit(self, X, y, depth=0):
        """Treina a árvore recursivamente."""
        self.nodes_count += 1

        if depth == 0:
            print(
                f"\n[INFO] Iniciando treinamento da árvore (max_depth={self.max_depth})"
            )

        # Critérios de parada
        if depth >= self.max_depth or len(np.unique(y)) == 1:
            return np.bincount(y.astype(int)).argmax()

        best_gain = 0
        best_feat, best_thresh = None, None

        # Busca o melhor split
        for feature in range(X.shape[1]):
            values = np.unique(X[:, feature])
            for threshold in values:
                gain = information_gain(X[:, feature], y, threshold)
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feature
                    best_thresh = threshold

        # Caso não haja ganho, retorna nó folha
        if best_gain == 0 or best_feat is None:
            return np.bincount(y.astype(int)).argmax()

        left_mask = X[:, best_feat] <= best_thresh
        right_mask = X[:, best_feat] > best_thresh

        # Cria subárvores
        left_subtree = self.fit(X[left_mask], y[left_mask], depth + 1)
        right_subtree = self.fit(X[right_mask], y[right_mask], depth + 1)

        # Retorna estrutura do nó
        return {
            "feature": best_feat,
            "threshold": best_thresh,
            "left": left_subtree,
            "right": right_subtree,
        }

    def predict_one(self, x, tree=None):
        """Prediz a classe para uma única amostra."""
        if tree is None:
            tree = self.tree

        if not isinstance(tree, dict):
            return tree

        if x[tree["feature"]] <= tree["threshold"]:
            return self.predict_one(x, tree["left"])
        else:
            return self.predict_one(x, tree["right"])

    def predict(self, X):
        """Prediz classes para todas as amostras."""
        return np.array([self.predict_one(x) for x in X])


# ==============================================================
# 3. Execução experimental
# ==============================================================


def run_experiment(max_depth):
    """Executa o treino e avalia métricas com profundidade específica."""
    global X_train, X_test, y_train, y_test

    model = DecisionTree(max_depth=max_depth)

    print(f"\n[INFO] Iniciando experimento com max_depth={max_depth}...")
    start = time.time()
    model.tree = model.fit(X_train, y_train)
    end = time.time()

    y_pred = model.predict(X_test)
    acc = np.mean(y_pred == y_test)

    # Cálculo de métricas adicionais
    tp = np.sum((y_test == 1) & (y_pred == 1))
    tn = np.sum((y_test == 0) & (y_pred == 0))
    fp = np.sum((y_test == 0) & (y_pred == 1))
    fn = np.sum((y_test == 1) & (y_pred == 0))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = (
        2 * (precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0
    )

    print(
        f"[RESULT] max_depth={max_depth} | acc={acc:.3f} | prec={precision:.3f} | rec={recall:.3f} | f1={f1:.3f} | nós={model.nodes_count} | tempo={round(end - start,3)}s"
    )

    return {
        "Parâmetro (max_depth)": max_depth,
        "Acurácia": round(acc, 3),
        "Precisão": round(precision, 3),
        "Revocação": round(recall, 3),
        "F1-score": round(f1, 3),
        "Nós": model.nodes_count,
        "Profundidade": max_depth,
        "Tempo (s)": round(end - start, 3),
    }


# ==============================================================
# 4. Carregar dataset
# ==============================================================

print("[INFO] Carregando dataset...")
df = pd.read_csv("synthetic_dog_breed_health_data.csv")

# Converter alvo para binário
df["Healthy"] = df["Healthy"].map({"Yes": 1, "No": 0})

# Selecionar apenas colunas numéricas (para simplificar)
df = df.select_dtypes(include=["number"]).dropna()

# Separar X e y
X = df.drop("Healthy", axis=1).values
y = df["Healthy"].values

# Dividir treino/teste (80/20)
np.random.seed(42)
indices = np.arange(len(X))
np.random.shuffle(indices)
split = int(0.8 * len(X))
train_idx, test_idx = indices[:split], indices[split:]
X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print(f"[INFO] Dados carregados: {len(X_train)} treino | {len(X_test)} teste")

# ==============================================================
# 5. Rodar experimentos
# ==============================================================

results = []
for depth in [3, 5, 10]:
    results.append(run_experiment(depth))

# ==============================================================
# 6. Mostrar resultados
# ==============================================================

results_df = pd.DataFrame(results)
print("\n=== Resultados dos Experimentos ===\n")
print(results_df.to_string(index=False))

# Gráfico
plt.figure()
plt.plot(results_df["Profundidade"], results_df["Acurácia"], marker="o")
plt.xlabel("Profundidade máxima")
plt.ylabel("Acurácia")
plt.title("Efeito da profundidade na acurácia")
plt.grid(True)
plt.savefig("resultados_experimentos.png")
print("[GRÁFICO] Gerado 'resultados_experimentos.png'")
