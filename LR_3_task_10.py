import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.covariance import GraphicalLassoCV
from sklearn.cluster import AffinityPropagation
from sklearn.decomposition import PCA

# ---------- 1) Список тикерів ----------
symbols = [
    "AAPL", "MSFT", "GOOGL", "AMZN",
    "META", "TSLA", "NVDA", "JPM",
    "DIS", "KO", "PEP", "INTC"
]

# ---------- 2) Завантаження котирувань ----------
try:
    import yfinance as yf
except ImportError as e:
    raise ImportError("Немає yfinance. Встанови: pip install yfinance") from e

start_date = "2022-01-01"
end_date = "2023-01-01"

data = yf.download(
    tickers=symbols,
    start=start_date,
    end=end_date,
    interval="1d",
    auto_adjust=False,
    progress=False,
    group_by="ticker",
    threads=False
)

# ---------- 3) Open/Close diff для кожної компанії ----------
valid_symbols = []
diff_series = []

for sym in symbols:
    try:
        df = data[sym]
        if df is None or df.empty:
            continue
        if "Open" not in df.columns or "Close" not in df.columns:
            continue

        diff = (df["Close"] - df["Open"])

        diff = diff.replace([np.inf, -np.inf], np.nan).dropna()

        if diff.shape[0] < 60:
            continue

        valid_symbols.append(sym)
        diff_series.append(diff.to_numpy(dtype=float))
    except Exception:
        continue

if len(valid_symbols) < 5:
    raise RuntimeError(
        "Не вдалося завантажити достатньо даних для кластеризації.\n"
        "Спробуй змінити список symbols або перезапустити Python/IDE.\n"
        "Якщо треба — зроблю офлайн-версію без інтернету."
    )

# ---------- 4) Робимо матрицю однакової довжини ----------
min_len = min(len(arr) for arr in diff_series)
diff_series = [arr[-min_len:] for arr in diff_series]

X = np.vstack(diff_series)

print("Loaded companies:", valid_symbols)
print("Raw matrix shape (companies x days):", X.shape)

X[np.isinf(X)] = np.nan

mask = ~np.isnan(X).any(axis=0)
X = X[:, mask]

if X.shape[1] < 10:
    raise RuntimeError(
        f"Після очищення даних залишилось занадто мало днів: {X.shape[1]}. "
        "Спробуй інший період або інші тикери."
    )

stds = X.std(axis=1)
for i in range(len(stds)):
    if stds[i] == 0:
        X[i] += np.random.normal(0, 1e-6, size=X.shape[1])

print("Cleaned matrix shape (companies x days):", X.shape)

# ---------- 6) Нормалізація ----------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_for_graph = X_scaled.T

# ---------- 7) Модель графа (GraphLassoCV) ----------
edge_model = GraphicalLassoCV()
edge_model.fit(X_for_graph)

similarity = edge_model.covariance_

# ---------- 8) Affinity Propagation ----------
affprop = AffinityPropagation(affinity="precomputed", random_state=42)
affprop.fit(similarity)
labels = affprop.labels_

print("Number of clusters:", len(np.unique(labels)))

# ---------- 9) Вивід кластерів ----------
for cluster_id in np.unique(labels):
    members = np.array(valid_symbols)[labels == cluster_id]
    print(f"\nCluster {cluster_id}: {', '.join(members)}")

# ---------- 10) Візуалізація (PCA) ----------
coords = PCA(n_components=2, random_state=42).fit_transform(similarity)

plt.figure()
plt.scatter(coords[:, 0], coords[:, 1], c=labels, s=100)
for i, sym in enumerate(valid_symbols):
    plt.text(coords[i, 0], coords[i, 1], sym, fontsize=9)
plt.title("Affinity Propagation clusters (PCA projection)")
plt.xticks(())
plt.yticks(())
plt.show()