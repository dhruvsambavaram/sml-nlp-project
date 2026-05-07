import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC 
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from scipy.stats import mode


def evaluate(y_true, y_pred):
    return accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, average="macro")


def run_models(X, y):
    results = {}

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    results["LogReg"] = evaluate(y_test, lr.predict(X_test))

    svm = SVC(kernel="linear")
    svm.fit(X_train, y_train)
    results["SVM"] = evaluate(y_test, svm.predict(X_test))

    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    results["KNN"] = evaluate(y_test, knn.predict(X_test))

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(X)

    mapped = np.zeros_like(clusters)
    for i in range(4):
        mask = clusters == i
        if np.sum(mask) > 0:
            mapped[mask] = mode(y[mask], keepdims=True)[0]

    results["KMeans"] = evaluate(y, mapped)

    return results