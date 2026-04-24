import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# PRUNABLE LINEAR LAYER
# =========================
class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features))

        self.gate_scores = nn.Parameter(torch.randn(out_features, in_features) * 0.3 - 0.3)

    def forward(self, x):
        gates = torch.sigmoid(6 * self.gate_scores)

        hard_gates = (gates > 0.4).float()
        gates = hard_gates.detach() - gates.detach() + gates

        pruned_weights = self.weight * gates
        return torch.matmul(x, pruned_weights.t()) + self.bias

    def get_gates(self):
        return torch.sigmoid(6 * self.gate_scores)


# =========================
# MODEL
# =========================
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(32*32*3, 256)
        self.fc2 = PrunableLinear(256, 128)
        self.fc3 = PrunableLinear(128, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# =========================
# DATA
# =========================
transform = transforms.Compose([
    transforms.ToTensor()
])

trainset = torchvision.datasets.CIFAR10(root='./data', train=True,
                                        download=True, transform=transform)

testset = torchvision.datasets.CIFAR10(root='./data', train=False,
                                       download=True, transform=transform)

trainset.data = trainset.data[:10000]
trainset.targets = trainset.targets[:10000]

trainloader = torch.utils.data.DataLoader(trainset, batch_size=128, shuffle=True)
testloader = torch.utils.data.DataLoader(testset, batch_size=128)


# =========================
# SPARSITY LOSS
# =========================
def compute_sparsity_loss(model):
    loss = 0
    for m in model.modules():
        if isinstance(m, PrunableLinear):
            loss += torch.mean(torch.sigmoid(6 * m.gate_scores))
    return loss


# =========================
# TRAIN
# =========================
def train_model(lambda_val):
    model = Net().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(5):
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)

            cls_loss = criterion(outputs, labels)

            sparsity_loss = compute_sparsity_loss(model)
            effective_lambda = lambda_val * (epoch / 5)

            loss = cls_loss + effective_lambda * sparsity_loss
            loss.backward()
            optimizer.step()

    return model


# =========================
# EVALUATION
# =========================
def evaluate(model):
    correct = 0
    total = 0
    all_gates = []

    with torch.no_grad():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)

            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    for m in model.modules():
        if isinstance(m, PrunableLinear):
            all_gates.append(m.get_gates().view(-1))

    all_gates = torch.cat(all_gates)

    threshold = 0.1
    sparsity = (all_gates < threshold).float().mean().item() * 100

    accuracy = 100 * correct / total
    return accuracy, sparsity, all_gates.cpu()


# =========================
# RUN
# =========================
lambdas = [0.001, 0.01, 0.05]

results = []
best_gates = None

for lam in lambdas:
    print(f"\nTraining with lambda={lam}")
    model = train_model(lam)

    acc, sparsity, gates = evaluate(model)

    print(f"Accuracy: {acc:.2f}% | Sparsity: {sparsity:.2f}%")

    results.append((lam, acc, sparsity))
    best_gates = gates


# =========================
# RESULTS
# =========================
print("\n=== RESULTS ===")
print("Lambda\tAccuracy\tSparsity")
for r in results:
    print(f"{r[0]}\t{r[1]:.2f}\t\t{r[2]:.2f}")


# =========================
# PLOT (UPDATED)
# =========================
plt.hist(best_gates.detach().numpy(), bins=50)
plt.title("Gate Distribution (Bimodal Expected)")
plt.xlabel("Gate Value")
plt.ylabel("Frequency")

# 🔥 SAVE IMAGE (IMPORTANT)
plt.savefig("gate_distribution.png")

plt.show()