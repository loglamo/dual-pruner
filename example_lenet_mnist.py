"""
Example: Training Dual-Pruner on LeNet-5 with MNIST
This is the easiest and fastest option for your laptop
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import sys

from dual_pruner import DualPruner, print_model_info


class LeNet5(nn.Module):
    """LeNet-5 architecture for MNIST"""
    def __init__(self):
        super(LeNet5, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
    
    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def train_model(model, train_loader, val_loader, device, epochs=5):
    """Train the base model before pruning"""
    print("\n" + "="*60)
    print("Training Base LeNet-5 Model")
    print("="*60)
    
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            if batch_idx % 100 == 0:
                print(f"  Epoch {epoch+1}/{epochs}, Batch {batch_idx}/{len(train_loader)}, "
                      f"Loss: {loss.item():.4f}")
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                _, predicted = output.max(1)
                val_total += target.size(0)
                val_correct += predicted.eq(target).sum().item()
        
        train_acc = 100. * correct / total
        val_acc = 100. * val_correct / val_total
        print(f"\nEpoch {epoch+1}/{epochs}:")
        print(f"  Train Accuracy: {train_acc:.2f}%")
        print(f"  Val Accuracy: {val_acc:.2f}%")
    
    return model


def main():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Data loading
    print("\nLoading MNIST dataset...")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, 
                                  transform=transform)
    val_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False, num_workers=2)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Create and train base model
    model = LeNet5()
    print("\n--- Base Model Information ---")
    print_model_info(model)
    
    # Train the base model
    model = train_model(model, train_loader, val_loader, device, epochs=5)
    
    print("\n--- Trained Model Information ---")
    print_model_info(model)
    
    # Save trained model
    torch.save(model.state_dict(), 'lenet5_mnist_base.pth')
    print("\nBase model saved to: lenet5_mnist_base.pth")
    
    # Apply Dual-Pruner
    print("\n" + "="*60)
    print("Starting Dual-Pruner")
    print("="*60)
    
    pruner = DualPruner(
        model=model,
        device=device,
        memory_constraint=5.0,      # 5 MB constraint
        flops_constraint=1e7,        # 10M FLOPs constraint
        accuracy_threshold=0.95,     # Maintain at least 95% accuracy
        alpha=0.6,                   # Weight for accuracy
        beta=0.4                     # Weight for compression
    )
    
    print(f"\nNumber of Coarse-grained agents: {len(pruner.coarse_agents)}")
    print(f"Number of Fine-grained agents: {len(pruner.fine_agents)}")
    
    # Train pruner (reduce episodes for faster testing)
    pruned_model = pruner.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_episodes=10,           # Reduced for faster testing
        max_steps_per_episode=5    # Reduced for faster testing
    )
    
    # Print final results
    print("\n" + "="*60)
    print("Pruning Complete!")
    print("="*60)
    
    if pruned_model is not None:
        print("\n--- Pruned Model Information ---")
        print_model_info(pruned_model)
        
        # Save pruned model
        torch.save(pruned_model.state_dict(), 'lenet5_mnist_pruned.pth')
        print("\nPruned model saved to: lenet5_mnist_pruned.pth")
        
        # Final evaluation
        pruned_model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = pruned_model(data)
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()
        
        final_accuracy = 100. * correct / total
        print(f"\nFinal Test Accuracy: {final_accuracy:.2f}%")
    else:
        print("\nPruning failed - no valid model produced")


if __name__ == '__main__':
    main()
