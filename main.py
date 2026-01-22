import kagglehub
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import numpy as np

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn

# -----------------------------
# 1) Load data
# -----------------------------
path = kagglehub.dataset_download("mchilamwar/predict-concrete-strength")
print("Path to dataset files:", path)

df = pd.read_csv(f"{path}/ConcreteStrengthData.csv")

print(df.head())
print("Dataset shape:", df.shape)
print("Columns in dataset:", df.columns.tolist())
print("Data types:\n", df.dtypes)
print("Missing values in each column:\n", df.isnull().sum())
print("Statistical summary:\n", df.describe())

target_col = "Strength"

# -----------------------------
# 2) EDA: target distribution
# -----------------------------
plt.figure(figsize=(6, 4))
plt.hist(df[target_col], bins=70, edgecolor="black")
plt.title("Target feature distribution (Strength)")
plt.xlabel("Strength")
plt.ylabel("Count")
plt.tight_layout()
plt.show()

# Correlation matrix (numeric)
correlation_matrix = df.corr(numeric_only=True)
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.show()

# -----------------------------
# 3) Select features 
# -----------------------------
num = df.select_dtypes(include="number").copy()
corr_pearson = num.corr(method="pearson")[target_col].drop(target_col)

features = corr_pearson.index.tolist()

# -----------------------------
# 4) Prepare X/y using ONLY selected features
# -----------------------------
X = df[features].values.astype("float32")
y = df[target_col].values.astype("float32").reshape(-1, 1)

# Split BEFORE scaling (avoid leakage)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=42, test_size=0.33
)

# Scale using train only
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train).astype("float32")
X_test  = scaler.transform(X_test).astype("float32")

# Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)

X_test  = torch.tensor(X_test, dtype=torch.float32)
y_test  = torch.tensor(y_test, dtype=torch.float32)

print("X_train shape:", X_train.shape, "y_train shape:", y_train.shape)
print("X_test  shape:", X_test.shape,  "y_test  shape:", y_test.shape)

# -----------------------------
# 5) Model
# -----------------------------
class ConcreteNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 32)
        self.out = nn.Linear(32, 1)
        self.act = nn.ReLU()

    def forward(self, x):
        x = self.act(self.fc1(x))
        x = self.act(self.fc2(x))
        x = self.out(x)
        return x

model = ConcreteNet(input_dim=X_train.shape[1])
print(model)

# -----------------------------
# 6) Training setup
# -----------------------------
criterion = nn.MSELoss()

lr = 0.01
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

epochs = 200
batch_size = 64

# -----------------------------
# 7) Training loop (without DataLoader)
# -----------------------------
train_losses = []
n = X_train.shape[0]

for epoch in range(1, epochs + 1):
    model.train()

    perm = torch.randperm(n)  # shuffle indices
    epoch_loss_sum = 0.0

    for i in range(0, n, batch_size):
        idx = perm[i:i + batch_size]

        xb = X_train[idx]
        yb = y_train[idx]

        optimizer.zero_grad()
        preds = model(xb)
        loss = criterion(preds, yb)
        loss.backward()
        optimizer.step()

        epoch_loss_sum += loss.item() * xb.size(0)

    epoch_loss = epoch_loss_sum / n
    train_losses.append(epoch_loss)

    if epoch == 1 or epoch % 20 == 0:
        print(f"Epoch {epoch:3d}/{epochs} | Train MSE: {epoch_loss:.4f}")

# -----------------------------
# 8) Evaluation
# -----------------------------
model.eval()
with torch.no_grad():
    y_pred_t = model(X_test)

y_true = y_test.numpy().reshape(-1)
y_pred = y_pred_t.numpy().reshape(-1)

mse = mean_squared_error(y_true, y_pred)
mae = mean_absolute_error(y_true, y_pred)
r2  = r2_score(y_true, y_pred)

print(f"Test MSE: {mse:.4f}")
print(f"Test MAE: {mae:.4f}")
print(f"Test R2 : {r2:.4f}")

# -----------------------------
# 9) Plots
# -----------------------------
plt.figure(figsize=(6, 4))
plt.plot(train_losses)
plt.title("Training Loss (MSE) over epochs")
plt.xlabel("Epoch")
plt.ylabel("MSE")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 6))
plt.scatter(y_true, y_pred, alpha=0.6)
plt.title("Actual vs Predicted Strength")
plt.xlabel("Actual Strength")
plt.ylabel("Predicted Strength")

min_v = min(y_true.min(), y_pred.min())
max_v = max(y_true.max(), y_pred.max())
plt.plot([min_v, max_v], [min_v, max_v], linewidth=2)

plt.tight_layout()
plt.show()
