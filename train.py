import torch
import torch.optim as optim
import torch.nn.functional as F
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from torch.utils.tensorboard import SummaryWriter
from model import Net
from tqdm import tqdm



train_data = datasets.CIFAR10(root='./datasets', train=True, download=True, transform=transforms.ToTensor())
test_data = datasets.CIFAR10(root='./datasets', train=False, download=True, transform=transforms.ToTensor())

print(f"训练数据集长度 {len(train_data)}")
print(f"测试数据集长度 {len(test_data)}")

train_loader = torch.utils.data.DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=64, shuffle=True)

net = Net()
criterion = nn.CrossEntropyLoss()
optim = optim.SGD(net.parameters(), lr=0.01)
writer = SummaryWriter("train_tensorboard")

# 将网络、损失函数挂载到GPU
# 方法一
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
net.to(device)
criterion.to(device)

# # 方法二 or
# net = net.cuda()
# loss = loss.cuda()

epoch = 40

for i in range(epoch):

    net.train()  # 在使用dropout等层时，需要调用

    train_loss = 0
    train_correct = 0
    train_total = 0
    step = 0

    loop = tqdm((train_loader), total = len(train_loader), desc=f"Epoch [{i+1}/{epoch}")
    for data in loop:
        images, labels = data
        # 将数据挂载到gpu
        images = images.cuda()
        labels = labels.cuda()

        outputs = net(images)

        loss = criterion(outputs, labels)

        optim.zero_grad()
        loss.backward()
        optim.step()

        step += 1

        # loss
        train_loss += loss.item()

        # acc
        train_correct += (outputs.argmax(dim=1) == labels).float().sum().item()
        train_total += labels.size(0)

        acc = train_correct / train_total
        avg_loss = train_loss / len(train_loader)

        # print(labels.shape, predicts.shape)

        loop.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{acc:.4f}")

        if (step % 100 == 0):
            writer.add_scalar("train/loss", avg_loss, i*len(train_loader) + step)
            writer.add_scalar("train/acc", acc, i*len(train_loader) + step)

    # 测试
    net.eval() # 在使用dropout等层时，需要调用

    test_running_loss = 0
    test_correct = 0
    test_total = 0
    test_step = 0

    with torch.no_grad():
        test_loop = tqdm(test_loader, total=len(test_loader), desc=f"Epoch[{i+1}/{epoch} Test]")
        for data in test_loop:
            test_images, test_labels = data
            test_images = test_images.cuda()
            test_labels = test_labels.cuda()
            test_outputs = net(test_images)

            test_step += 1

            # loss
            test_loss = loss(test_outputs, test_labels)
            test_running_loss += test_loss
            test_avg_loss = test_running_loss / test_step

            # acc
            test_predicts = F.softmax(test_outputs, dim=1).argmax(dim=1)
            test_correct += (test_predicts == test_labels).sum().item()
            test_total += test_labels.size(0)
            test_acc = test_correct / test_total

            test_loop.set_postfix(loss=f"{test_avg_loss:.4f}", acc=f"{test_acc:.4f}")

    writer.add_scalar("test/loss", test_avg_loss, i*len(test_loader) + test_step)
    writer.add_scalar("test/acc", test_acc, i*len(test_loader) + test_step)

    torch.save(net.state_dict(), f"checkpoint/net{i}.pth")
    # print("model save successfully")

writer.close()