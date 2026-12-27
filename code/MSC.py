import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

# 读取Excel数据集
data = pd.read_excel('3m.3m/3.0_10-4.xlsx')

# 提取特征和标签
X = data.iloc[:, 0:6].values  # 前6列作为特征
y = data.iloc[:, 6:9].values  # 最后3列作为标签 (x, y, z)

# 将数据转换为Tensor
X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)  # 形状为 (num_samples, 1, 6)
y = torch.tensor(y, dtype=torch.float32)

# 创建数据集和数据加载器
dataset = TensorDataset(X, y)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)


# 定义简化后的多尺度卷积模型
class SimplifiedMultiScaleCNN(nn.Module):
    def __init__(self):
        super(SimplifiedMultiScaleCNN, self).__init__()

        # 多尺度卷积层（三种不同核尺寸）
        self.conv1 = nn.Conv1d(1, 16, kernel_size=1, padding=0)  # 1x1卷积
        self.conv3 = nn.Conv1d(1, 16, kernel_size=3, padding=1)  # 3x3卷积
        self.conv5 = nn.Conv1d(1, 16, kernel_size=5, padding=2)  # 5x5卷积

        # 三层全连接层
        self.fc1 = nn.Linear(48 * 6, 128)  # 输入维度：16*3=48通道 * 6特征
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 3)  # 输出3个坐标值

    def forward(self, x):
        # 多尺度卷积
        x1 = torch.relu(self.conv1(x))  # 1x1卷积
        x2 = torch.relu(self.conv3(x))  # 3x3卷积
        x3 = torch.relu(self.conv5(x))  # 5x5卷积

        # 拼接特征
        x = torch.cat((x1, x2, x3), dim=1)  # 沿通道维度拼接

        # 展平
        x = x.view(x.size(0), -1)

        # 全连接层
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)

        return x


# 创建模型、定义损失函数和优化器
model = SimplifiedMultiScaleCNN()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)


# 训练模型
def train_model(model, train_loader, val_loader, criterion, optimizer, epochs=100):
    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for inputs, targets in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_loss = running_loss / len(train_loader)
        train_losses.append(train_loss * 100)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()

        val_loss = val_loss / len(val_loader)
        val_losses.append(val_loss * 100)

        print(f"Epoch [{epoch + 1}/{epochs}], Training Loss: {train_loss:.4f}, Validation Loss: {val_loss:.4f}")

    return train_losses, val_losses


# 训练并计时
start_time = time.time()
train_losses, val_losses = train_model(model, train_loader, val_loader, criterion, optimizer)
end_time = time.time()
print(f"总训练时间: {end_time - start_time:.2f}秒")

# 绘制损失曲线
plt.figure(figsize=(10, 6))
plt.plot(train_losses, label='Training Loss')
plt.plot(val_losses, label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss (MSE)')
plt.title('Training and Validation Loss')
plt.legend()
plt.savefig('loss_curve.png')
plt.show()
