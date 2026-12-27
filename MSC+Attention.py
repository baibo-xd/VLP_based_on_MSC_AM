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
X = data.iloc[:, 0:6].values  # 修改特征为前7列
y = data.iloc[:, 6:9].values  # 标签 (x, y, z)

# 将数据转换为Tensor
X = torch.tensor(X, dtype=torch.float32).unsqueeze(1)  # 调整形状为 (num_samples, 1, 7)
y = torch.tensor(y, dtype=torch.float32)

# 创建数据集和数据加载器
dataset = TensorDataset(X, y)
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)


# 定义多尺度卷积和注意力机制结合的模型
class MultiScaleCNNWithAttention(nn.Module):
    def __init__(self):
        super(MultiScaleCNNWithAttention, self).__init__()

        # 多尺度卷积模块
        self.conv1 = nn.Conv1d(1, 16, kernel_size=1, padding=0)  # 输入通道未变，输出为16
        self.conv3 = nn.Conv1d(1, 16, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(1, 16, kernel_size=5, padding=2)

        # 注意力机制
        self.attention_dense = nn.Linear(48 * 6, 48 * 6)  # 调整输入维度以适应展平后的张量

        # 全连接层
        self.fc1 = nn.Linear(48 * 6, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 3)

    def forward(self, x):
        # 多尺度卷积
        x1 = torch.relu(self.conv1(x))
        x2 = torch.relu(self.conv3(x))
        x3 = torch.relu(self.conv5(x))

        # 拼接卷积结果 (batch_size, 48, 7)
        x_concat = torch.cat((x1, x2, x3), dim=1)

        # 注意力机制
        flat = x_concat.view(x_concat.size(0), -1)  # 将张量展平为 (batch_size, 48 * 7)
        attention_weights = torch.softmax(self.attention_dense(flat), dim=1)
        attention_applied = attention_weights.view(x_concat.size()) * x_concat

        # 平坦化
        flat = attention_applied.view(attention_applied.size(0), -1)

        # 全连接层
        x = torch.relu(self.fc1(flat))
        x = torch.relu(self.fc2(x))
        output = self.fc3(x)

        return output


# 创建模型、定义损失函数和优化器
model = MultiScaleCNNWithAttention()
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
        train_losses.append(train_loss*100)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item()

        val_loss = val_loss / len(val_loader)
        val_losses.append(val_loss*100)

        print(f"Epoch [{epoch + 1}/{epochs}], Training Loss: {train_loss:.4f}, Validation Loss: {val_loss:.4f}")

    return train_losses, val_losses


start_time = time.time()  # 记录开始时间

# 执行训练
train_losses, val_losses = train_model(model, train_loader, val_loader, criterion, optimizer)

end_time = time.time()  # 记录结束时间
training_time = end_time - start_time
print("总训练时间: {:.2f} 秒".format(training_time))

# 绘制训练和验证损失曲线
plt.plot(train_losses, label='Training Loss')
plt.plot(val_losses, label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss (MSE)')
plt.title('Training and Validation Loss')
plt.legend()
plt.savefig('Attention_CNN/2.8_10-111.png')
plt.show()
