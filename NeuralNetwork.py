import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt


# ── 1. Load and prepare the data ──────────────────────────────
def preparations():
    iris = load_iris()
    X = iris.data.astype(np.float32)
    y = iris.target.astype(np.int64)

    # Train/validation/test split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )

    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return X_train, y_train, X_val, y_val, X_test, y_test, iris

# ── 2. Define the PyTorch model ───────────────────────────────
class IrisClassifier(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=8, num_classes=3):
        super(IrisClassifier, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x):
        return self.network(x)





# ── 3. Training setup ─────────────────────────────────────────
def train(model, X_train, y_train, X_val, y_val, learning_rate=0.01, print_res_flag=False):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Convert to torch tensors
    train_dataset = TensorDataset(
        torch.tensor(X_train), torch.tensor(y_train)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val), torch.tensor(y_val)
    )

    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

    EPOCHS = 200
    return train_loop(model, optimizer, criterion, train_loader, val_loader, EPOCHS, print_res_flag)


# ── 4. Training loop ──────────────────────────────────────────
def train_loop(model, optimizer, criterion, train_loader, val_loader, EPOCHS, print_results=False):
    train_losses = []
    val_accuracies = []

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)

        # Validation
        model.eval()
        val_preds = []
        val_true = []
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X)
                _, predicted = torch.max(outputs, 1)
                val_preds.extend(predicted.numpy())
                val_true.extend(batch_y.numpy())

        val_acc = accuracy_score(val_true, val_preds)
        val_accuracies.append(val_acc)

        if (epoch + 1) % 50 == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}] Loss: {avg_loss:.4f}  "
                f"Val Accuracy: {val_acc:.4f}")

    return train_losses, val_accuracies

# ── 5. Evaluate on test set ───────────────────────────────────
def evaluate(model, X_test, y_test, iris, print_result=False):
    model.eval()
    X_test_tensor = torch.tensor(X_test)
    with torch.no_grad():
        outputs = model(X_test_tensor)
        _, predicted = torch.max(outputs, 1)

    y_pred = predicted.numpy()
    test_acc = accuracy_score(y_test, y_pred)
    model.train()

    if print_result:
        print(f"\nTest Accuracy: {test_acc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=iris.target_names))

        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))


# ── 6. Plot training curves ───────────────────────────────────
def save_print_statistics(train_losses, val_accuracies):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(train_losses, label="Training Loss")
    axes[0].set_title("Loss Over Epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(val_accuracies, label="Validation Accuracy", color="green")
    axes[1].set_title("Validation Accuracy Over Epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("iris_training.png", dpi=150)
    plt.show()