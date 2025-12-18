"""
Example: Training Dual-Pruner on VGG-16 (Small) with CIFAR-10
Medium difficulty - suitable for laptops with limited GPU
"""

import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from dual_pruner import DualPruner, print_model_info


class VGG16Small(nn.Module):
    """
    Smaller version of VGG-16 for CIFAR-10
    Reduces channels to make it more suitable for laptop training
    """
    def __init__(self, num_classes=10):
        super(VGG16Small, self).__init__()
        
        # Feature extractor (reduced channels)
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        # Classifier
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 2 * 2, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def train_model(model, train_loader, val_loader, device, epochs=20):
    """Train the base model before pruning"""
    print("\n" + "="*60)
    print("Training Base VGG-16-Small Model")
    print("="*60)
    
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, 
                               weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, 
                                                     milestones=[10, 15], 
                                                     gamma=0.1)
    
    best_acc = 0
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
        
        scheduler.step()
        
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
        print(f"  Learning Rate: {optimizer.param_groups[0]['lr']:.6f}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'vgg16_cifar10_best.pth')
            print(f"  ✓ Best model saved! (Acc: {best_acc:.2f}%)")
    
    # Load best model
    model.load_state_dict(torch.load('vgg16_cifar10_best.pth'))
    return model


def main():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Data loading with augmentation
    print("\nLoading CIFAR-10 dataset...")
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    train_dataset = datasets.CIFAR10('./data', train=True, download=True, 
                                    transform=transform_train)
    val_dataset = datasets.CIFAR10('./data', train=False, transform=transform_test)
    
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, 
                             num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, 
                           num_workers=2, pin_memory=True)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Create and train base model
    model = VGG16Small(num_classes=10)
    print("\n--- Base Model Information ---")
    print_model_info(model)
    
    # Option 1: Train from scratch (takes time)
    print("\nOption 1: Train from scratch (will take 30-60 minutes)")
    print("Option 2: Skip training and use random weights (for quick testing)")
    choice = input("Enter 1 or 2: ").strip()
    
    if choice == '1':
        model = train_model(model, train_loader, val_loader, device, epochs=20)
        print("\n--- Trained Model Information ---")
        print_model_info(model)
    else:
        print("\nSkipping training, using random weights for demonstration...")
        model = model.to(device)
    
    # Apply Dual-Pruner
    print("\n" + "="*60)
    print("Starting Dual-Pruner")
    print("="*60)
    
    pruner = DualPruner(
        model=model,
        device=device,
        memory_constraint=20.0,      # 20 MB constraint
        flops_constraint=5e7,         # 50M FLOPs constraint
        accuracy_threshold=0.85,      # Maintain at least 85% accuracy
        alpha=0.6,                    # Weight for accuracy
        beta=0.4                      # Weight for compression
    )
    
    print(f"\nNumber of Coarse-grained agents: {len(pruner.coarse_agents)}")
    print(f"Number of Fine-grained agents: {len(pruner.fine_agents)}")
    
    # Train pruner
    pruned_model = pruner.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_episodes=15,
        max_steps_per_episode=8
    )
    
    # Print final results
    print("\n" + "="*60)
    print("Pruning Complete!")
    print("="*60)
    
    if pruned_model is not None:
        print("\n--- Pruned Model Information ---")
        print_model_info(pruned_model)
        
        # Save pruned model
        torch.save(pruned_model.state_dict(), 'vgg16_cifar10_pruned.pth')
        print("\nPruned model saved to: vgg16_cifar10_pruned.pth")


if __name__ == '__main__':
    main()
