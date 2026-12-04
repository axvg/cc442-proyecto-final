import numpy as np


def sigmoid(z):
    z = np.clip(z, -30, 30)
    return 1 / (1 + np.exp(-z))


class LogisticRegression:
    def __init__(self, lr=0.1, epochs=2000):
        self.lr = lr
        self.epochs = epochs

    # Normaliza X y ajusta los pesos con descenso de gradiente.
    def fit(self, X, y):
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std == 0] = 1
        X = (X - self.mean) / self.std

        n_rows, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        for epoch in range(self.epochs):
            prob = sigmoid(X @ self.weights + self.bias)
            error = prob - y
            self.weights = self.weights - self.lr * (X.T @ error) / n_rows
            self.bias = self.bias - self.lr * error.mean()
        return self

    # Devuelve la probabilidad de brote de cada fila.
    def predict_proba(self, X):
        X = (X - self.mean) / self.std
        return sigmoid(X @ self.weights + self.bias)


# Entropia de una lista de etiquetas 0/1.
def entropy(y):
    if len(y) == 0:
        return 0.0
    p = y.mean()
    if p == 0 or p == 1:
        return 0.0
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


# Prueba cortes "columna <= valor" y devuelve el de mayor razon de ganancia (C4.5).
def best_split(X, y, min_leaf):
    n_rows, n_features = X.shape
    parent_entropy = entropy(y)
    best = None
    best_ratio = 0.0
    for col in range(n_features):
        values = np.unique(X[:, col])
        if len(values) > 20:
            values = np.unique(np.percentile(X[:, col], np.linspace(5, 95, 20)))
        for value in values[:-1]:
            left = X[:, col] <= value
            n_left = left.sum()
            if n_left < min_leaf or n_rows - n_left < min_leaf:
                continue
            q = n_left / n_rows
            gain = parent_entropy - q * entropy(y[left]) - (1 - q) * entropy(y[~left])
            split_info = -q * np.log2(q) - (1 - q) * np.log2(1 - q)
            ratio = gain / split_info
            if ratio > best_ratio:
                best_ratio = ratio
                best = (col, value)
    return best


class DecisionTree:
    def __init__(self, max_depth=5, min_leaf=20):
        self.max_depth = max_depth
        self.min_leaf = min_leaf

    def fit(self, X, y):
        self.root = self.build(X, y, 0)
        return self

    # Crea un nodo; si no conviene cortar, queda como hoja con la proporcion de brotes.
    def build(self, X, y, depth):
        node = {"prob": y.mean()}
        if depth == self.max_depth or len(y) < 2 * self.min_leaf or entropy(y) == 0:
            return node
        split = best_split(X, y, self.min_leaf)
        if split is None:
            return node
        col, value = split
        left = X[:, col] <= value
        node["col"] = col
        node["value"] = value
        node["left"] = self.build(X[left], y[left], depth + 1)
        node["right"] = self.build(X[~left], y[~left], depth + 1)
        return node

    # Baja por el arbol hasta una hoja.
    def predict_row(self, row):
        node = self.root
        while "col" in node:
            if row[node["col"]] <= node["value"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["prob"]

    def predict_proba(self, X):
        return np.array([self.predict_row(row) for row in X])


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (X[:, 0] + 0.2 * rng.normal(size=400) > 0).astype(float)

    model = LogisticRegression().fit(X, y)
    acc_logistic = ((model.predict_proba(X) > 0.5) == y).mean()
    tree = DecisionTree(max_depth=3, min_leaf=10).fit(X, y)
    acc_tree = ((tree.predict_proba(X) > 0.5) == y).mean()
    print("logistic", round(acc_logistic, 3), "tree", round(acc_tree, 3))
    assert acc_logistic > 0.9 and acc_tree > 0.9
    assert tree.root["col"] == 0
