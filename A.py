import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, log_loss
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau,StepLR
import torchvision
import torchvision.transforms as transforms

test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((32, 32)),
    transforms.Normalize((0.5,), (0.5,))
])

train_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((32, 32)),
    transforms.RandomHorizontalFlip(),
    transforms.Normalize((0.5,), (0.5,))
])

train_df=pd.read_csv('Train.csv')
test_df=pd.read_csv('Test.csv')


class ImagePath(Dataset):
    def __init__(self, dataframe, transform):
        self.dataframe=dataframe
        self.transform = transform
        

    def __getitem__(self, index):
        ipath=self.dataframe.iloc[index]['Path']
        image=Image.open(ipath).convert('RGB')
        image=image.resize((32,32))
        image=self.transform(image)
        label=self.dataframe.iloc[index]['ClassId']
        return image,label


    def __len__(self):
        return len(self.dataframe)

tr_df=ImagePath(train_df, transform=train_transform)
te_df=ImagePath(test_df, transform=test_transform)

train_loader = DataLoader(tr_df, batch_size=32, shuffle=True)
test_loader = DataLoader(te_df, batch_size=32, shuffle=False)

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2= nn.BatchNorm2d(64)

        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 8 * 8, 512)
        self.fc2 = nn.Linear(512, 43)
        self.dropout = nn.Dropout(0.25)
        self.softmax = nn.Softmax(dim=1)
        self.relu=nn.ReLU()
    def flattened_size(self):
        return 64 * 8 * 8


    def forward(self, x):
        x = self.pool(self.relu(self.bn1(self.conv1(x))))
        x = self.pool(self.relu(self.bn2(self.conv2(x))))
        x = x.view(-1, self.flattened_size())
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        x=self.softmax(x)
        return x

class EarlyStopping:
    def __init__(self, patience=5, min_delta=0, restore_best_weights=True):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.restore_best_weights=restore_best_weights
        self.best_weights = None

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            if self.restore_best_weights:
                self.best_weights = model.state_dict().copy()
        else:
            self.counter += 1
        
        if self.counter >= self.patience:
            if self.restore_best_weights and self.best_weights is not None:
                model.load_state_dict(self.best_weights)
            return True
        return False

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = CNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = StepLR(optimizer, step_size=10, gamma=0.1)

#training loop
def train_model(model, train_loader, test_loader, criterion, optimizer, scheduler, num_epochs=2):
    early_stopping = EarlyStopping(patience=5, min_delta=0.01, restore_best_weights=True)
    train_losses = []  # ADD THIS
    val_losses = []    # ADD THIS
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)
        
        epoch_loss = running_loss / len(train_loader.dataset)
        train_losses.append(epoch_loss)  # ADD THIS
        
        # Validation phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
        
        val_loss /= len(test_loader.dataset)
        val_losses.append(val_loss)  # ADD THIS
        scheduler.step()
        
        print(f'Epoch {epoch+1}/{num_epochs}, Training Loss: {epoch_loss:.4f}, Validation Loss: {val_loss:.4f}')
        
        if early_stopping(val_loss):
            print("Early stopping triggered")
            break
    
    return train_losses, val_losses  # Now these exist!

def evaluate_model():
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            probabilities = F.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probabilities.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted')
    logloss_val = log_loss(all_labels, all_probs)
    
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
    print(f"Log Loss: {logloss_val:.4f}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'log_loss': logloss_val
    }


# Run training and evaluation
train_losses, val_losses = train_model(model, train_loader, test_loader, criterion, optimizer, scheduler, num_epochs=25)
metrics = evaluate_model()