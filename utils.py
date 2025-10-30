import torch
import torch.optim as optim
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from torch.utils.tensorboard import SummaryWriter
from model import Net


test_data = datasets.CIFAR10(root='./datasets', train=False, download=True, transform=transforms.ToTensor())
test_data_loader = DataLoader(test_data, batch_size=64)

net = Net()
net.load_state_dict(torch.load("checkpoint/net39.pth", weights_only=False))

total_acc = 0

net.eval()
with torch.no_grad():
    for data in test_data_loader:
        imgs, labels = data
        output = net(imgs)
        accuracy = (output.argmax(1) == labels).sum()
        total_acc += accuracy
    print(f"测试准确率{total_acc/len(test_data)}")
