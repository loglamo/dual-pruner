"""
Example: Training Dual-Pruner on ResNet-18 with CIFAR-10
ResNet-18 is more efficient than ResNet-50, better for laptop training
"""

import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

from dual_pruner import DualPruner, print_model_info


def get_resnet18_cifar10():
    """
    Get ResNet-18 adapted for CIFAR-10 (32x32 images)
    """
    model = models.resnet18(pretrained=False)
    
    # Modify first conv layer for CIFAR-10's 32x32 images
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()  # Remove maxpool for small images
    
    # Modify final fc layer for 10 classes
    model.fc = nn.Linear(model.fc.in_features, 10)
    
    return model


def train_model(model, train_loader, val_loader, device, epochs=100):
    """Train the base model before pruning"""
    print("\n" + "="*60)
    print("Training Base ResNet-18 Model")
    print("="*60)
    
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, 
                               weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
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
        
        # Validation every 5 epochs
        if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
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
                torch.save(model.state_dict(), 'resnet18_cifar10_best.pth')
                print(f"  ✓ Best model saved! (Acc: {best_acc:.2f}%)")
    
    # Load best model
    model.load_state_dict(torch.load('resnet18_cifar10_best.pth'))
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
    
    # Create base model
    model = get_resnet18_cifar10()
    print("\n--- Base Model Information ---")
    print_model_info(model)
    
    # Option to train or use pretrained
    print("\n" + "="*60)
    print("Training Options:")
    print("="*60)
    print("1. Train from scratch (recommended, ~1-2 hours)")
    print("2. Load pretrained weights (if available)")
    print("3. Skip training (use random weights for quick testing)")
    choice = input("Enter choice (1/2/3): ").strip()
    
    if choice == '1':
        model = train_model(model, train_loader, val_loader, device, epochs=100)
        print("\n--- Trained Model Information ---")
        print_model_info(model)
    elif choice == '2':
        try:
            model.load_state_dict(torch.load('resnet18_cifar10_best.pth'))
            print("Loaded pretrained weights from resnet18_cifar10_best.pth")
            model = model.to(device)
        except FileNotFoundError:
            print("Pretrained weights not found. Using random weights...")
            model = model.to(device)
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
        memory_constraint=30.0,       # 30 MB constraint
        flops_constraint=1e8,          # 100M FLOPs constraint
        accuracy_threshold=0.88,       # Maintain at least 88% accuracy
        alpha=0.6,                     # Weight for accuracy
        beta=0.4                       # Weight for compression
    )
    
    print(f"\nNumber of Coarse-grained agents: {len(pruner.coarse_agents)}")
    print(f"Number of Fine-grained agents: {len(pruner.fine_agents)}")
    
    # Train pruner
    pruned_model = pruner.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_episodes=20,
        max_steps_per_episode=10
    )
    
    # Print final results
    print("\n" + "="*60)
    print("Pruning Complete!")
    print("="*60)
    
    if pruned_model is not None:
        print("\n--- Pruned Model Information ---")
        print_model_info(pruned_model)
        
        # Save pruned model
        torch.save(pruned_model.state_dict(), 'resnet18_cifar10_pruned.pth')
        print("\nPruned model saved to: resnet18_cifar10_pruned.pth")
        
        # Detailed final evaluation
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


if __name__ == '__main__':
    main()
