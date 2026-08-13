import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import v2

import os
from pathlib import Path



class LROClassifier(nn.Module):
    def __init__(self, num_classes=3):
        super(LROClassifier, self).__init__()
        
        # (3, 256, 256) -> (32, 128, 128)
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=1, padding=1)
        
        # (32, 128, 128) -> (32, 64, 64)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)

        # (32, 64, 64) -> (32, 32, 32)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1)

        # (32, 32, 32) -> (32, 16, 16)
        self.conv4 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.fc1 = nn.Linear(256 * 16 * 16, 2048)
        self.fc2 = nn.Linear(2048, 256)
        self.fc3 = nn.Linear(256, num_classes)

        self.dropout_conv = nn.Dropout2d(p=0)
        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x):
        # apply convolutional layers
        x = self.dropout_conv(self.pool(F.relu(self.conv1(x))))
        x = self.dropout_conv(self.pool(F.relu(self.conv2(x))))
        x = self.dropout_conv(self.pool(F.relu(self.conv3(x))))
        x = self.dropout_conv(self.pool(F.relu(self.conv4(x))))
        
        # flatten tensor
        x = x.view(x.size(0), -1) 
        
        # apply dense layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

# Setup

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

root_dir = Path(__file__).resolve().parent
os.chdir(root_dir)

print("Using device", device)
print("New working directory:", os.getcwd())

model = LROClassifier(num_classes=3).to(device)

model.load_state_dict(torch.load('model.pth', weights_only=True))

image_transforms = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

image_transforms_aug = transforms.Compose([
    transforms.Resize((256, 256)),
    v2.RandomHorizontalFlip(p=0.5),
    v2.RandomVerticalFlip(p=0.5),
    v2.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])



# Get data

train_dataset = datasets.ImageFolder(root='train', transform=image_transforms_aug)
val_dataset = datasets.ImageFolder(root='val', transform=image_transforms)
test_dataset = datasets.ImageFolder(root='test', transform=image_transforms)

train_data_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_data_loader = DataLoader(val_dataset, batch_size=5000, shuffle=False)
test_data_loader = DataLoader(test_dataset, batch_size=5000, shuffle=False)


model.eval()
correct = 0
total = 0

with torch.no_grad():
  for inputs, labels in test_data_loader:
    inputs = inputs.to(device)
    labels = labels.to(device)

    outputs = model(inputs)

    _, predicted = torch.max(outputs, 1)

    total += labels.size(0)
    correct += (predicted == labels).sum().item()

    print((predicted == labels).sum().item())

accuracy = (correct / total) * 100
print(f'Accuracy: {accuracy:.2f}%')