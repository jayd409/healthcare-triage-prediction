import numpy as np

class Node:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value

class DecisionTree:
    def __init__(self, max_depth=4, min_samples_split=10):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None

    def gini(self, y):
        classes, counts = np.unique(y, return_counts=True)
        prob = counts / len(y)
        return 1 - np.sum(prob ** 2)

    def build(self, X, y, depth=0):
        n_classes = len(np.unique(y))
        n_samples, n_features = X.shape

        if depth >= self.max_depth or n_samples < self.min_samples_split or self.gini(y) == 0:
            most_common = np.bincount(y).argmax()
            return Node(value=most_common)

        best_gain = 0
        best_split = None
        parent_gini = self.gini(y)

        for feat_idx in range(n_features):
            X_col = X[:, feat_idx]
            thresholds = np.unique(X_col)

            for thresh in thresholds:
                left_mask = X_col <= thresh
                right_mask = ~left_mask

                if np.sum(left_mask) < 1 or np.sum(right_mask) < 1:
                    continue

                y_left, y_right = y[left_mask], y[right_mask]
                n_left, n_right = len(y_left), len(y_right)

                gini_left = self.gini(y_left)
                gini_right = self.gini(y_right)
                gini_child = (n_left / n_samples) * gini_left + (n_right / n_samples) * gini_right

                gain = parent_gini - gini_child

                if gain > best_gain:
                    best_gain = gain
                    best_split = (feat_idx, thresh, left_mask, right_mask)

        if best_split is None:
            most_common = np.bincount(y).argmax()
            return Node(value=most_common)

        feat_idx, thresh, left_mask, right_mask = best_split
        X_left, y_left = X[left_mask], y[left_mask]
        X_right, y_right = X[right_mask], y[right_mask]

        left = self.build(X_left, y_left, depth + 1)
        right = self.build(X_right, y_right, depth + 1)

        return Node(feature=feat_idx, threshold=thresh, left=left, right=right)

    def fit(self, X, y):
        self.tree = self.build(X, y)
        return self

    def predict_sample(self, x, node):
        if node.value is not None:
            return node.value
        if x[node.feature] <= node.threshold:
            return self.predict_sample(x, node.left)
        else:
            return self.predict_sample(x, node.right)

    def predict(self, X):
        return np.array([self.predict_sample(x, self.tree) for x in X])

class OneVsRest:
    def __init__(self, lr=0.05, epochs=100):
        self.lr = lr
        self.epochs = epochs
        self.classifiers = {}
        self.classes = None

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def fit(self, X, y):
        self.classes = np.unique(y)
        self.classifiers = {}

        for cls in self.classes:
            y_bin = (y == cls).astype(int)
            w = np.zeros(X.shape[1])
            b = 0

            for _ in range(self.epochs):
                z = X @ w + b
                pred = self.sigmoid(z)
                err = pred - y_bin

                dw = X.T @ err / len(X)
                db = np.mean(err)

                w -= self.lr * dw
                b -= self.lr * db

            self.classifiers[cls] = (w, b)
        return self

    def predict(self, X):
        scores = {}
        for cls, (w, b) in self.classifiers.items():
            z = X @ w + b
            scores[cls] = self.sigmoid(z)

        pred = np.zeros(len(X), dtype=int)
        for i in range(len(X)):
            pred[i] = max(scores.keys(), key=lambda k: scores[k][i])
        return pred
