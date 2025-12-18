"""
Utility functions for testing and visualizing Dual-Pruner results
"""

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, List


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Count total and trainable parameters in a model
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': total_params - trainable_params
    }


def calculate_sparsity(model: nn.Module) -> Dict[str, float]:
    """
    Calculate sparsity (percentage of zero weights) for each layer and overall
    """
    layer_sparsity = {}
    total_zeros = 0
    total_params = 0
    
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            weight = module.weight.data
            num_zeros = (weight == 0).sum().item()
            num_params = weight.numel()
            
            sparsity = 100.0 * num_zeros / num_params
            layer_sparsity[name] = sparsity
            
            total_zeros += num_zeros
            total_params += num_params
    
    overall_sparsity = 100.0 * total_zeros / total_params if total_params > 0 else 0.0
    
    return {
        'overall': overall_sparsity,
        'by_layer': layer_sparsity
    }


def compare_models(original_model: nn.Module, pruned_model: nn.Module):
    """
    Compare original and pruned models
    """
    print("\n" + "="*70)
    print("MODEL COMPARISON")
    print("="*70)
    
    # Parameter counts
    orig_params = count_parameters(original_model)
    pruned_params = count_parameters(pruned_model)
    
    print("\n📊 Parameter Counts:")
    print(f"  Original: {orig_params['total']:,}")
    print(f"  Pruned:   {pruned_params['total']:,}")
    print(f"  Reduction: {orig_params['total'] - pruned_params['total']:,} "
          f"({100 * (1 - pruned_params['total']/orig_params['total']):.2f}%)")
    
    # Memory usage
    orig_memory = (orig_params['total'] * 4) / (1024 ** 2)
    pruned_memory = (pruned_params['total'] * 4) / (1024 ** 2)
    
    print("\n💾 Memory Usage (FP32):")
    print(f"  Original: {orig_memory:.2f} MB")
    print(f"  Pruned:   {pruned_memory:.2f} MB")
    print(f"  Reduction: {orig_memory - pruned_memory:.2f} MB "
          f"({100 * (1 - pruned_memory/orig_memory):.2f}%)")
    
    # Sparsity
    orig_sparsity = calculate_sparsity(original_model)
    pruned_sparsity = calculate_sparsity(pruned_model)
    
    print("\n🎯 Sparsity:")
    print(f"  Original: {orig_sparsity['overall']:.2f}%")
    print(f"  Pruned:   {pruned_sparsity['overall']:.2f}%")
    
    # Layer-wise sparsity comparison
    print("\n📋 Layer-wise Sparsity Comparison:")
    print(f"  {'Layer Name':<30} {'Original':<12} {'Pruned':<12} {'Change':<12}")
    print("  " + "-"*66)
    
    for layer_name in pruned_sparsity['by_layer'].keys():
        orig_sp = orig_sparsity['by_layer'].get(layer_name, 0.0)
        pruned_sp = pruned_sparsity['by_layer'][layer_name]
        change = pruned_sp - orig_sp
        
        print(f"  {layer_name:<30} {orig_sp:>10.2f}% {pruned_sp:>10.2f}% {change:>+10.2f}%")


def visualize_weight_distribution(model: nn.Module, title: str = "Weight Distribution"):
    """
    Visualize weight distribution across layers
    """
    weights = []
    layer_names = []
    
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            weight = module.weight.data.cpu().numpy().flatten()
            weights.append(weight)
            layer_names.append(name)
    
    if not weights:
        print("No weights to visualize")
        return
    
    # Create figure
    fig, axes = plt.subplots(len(weights), 1, figsize=(10, 2*len(weights)))
    if len(weights) == 1:
        axes = [axes]
    
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    for idx, (weight, name) in enumerate(zip(weights, layer_names)):
        axes[idx].hist(weight, bins=50, alpha=0.7, color='blue', edgecolor='black')
        axes[idx].set_title(f"{name} (mean: {weight.mean():.4f}, std: {weight.std():.4f})")
        axes[idx].set_xlabel('Weight Value')
        axes[idx].set_ylabel('Frequency')
        axes[idx].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'weight_distribution_{title.replace(" ", "_")}.png', dpi=300, bbox_inches='tight')
    print(f"\nVisualization saved to: weight_distribution_{title.replace(' ', '_')}.png")
    plt.close()


def test_inference_speed(model: nn.Module, input_shape: tuple, 
                        device: torch.device, num_runs: int = 100):
    """
    Test inference speed of a model
    """
    model.eval()
    model = model.to(device)
    
    # Warm-up
    dummy_input = torch.randn(input_shape).to(device)
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)
    
    # Measure time
    import time
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    start_time = time.time()
    
    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(dummy_input)
    
    if device.type == 'cuda':
        torch.cuda.synchronize()
    
    end_time = time.time()
    
    avg_time = (end_time - start_time) / num_runs * 1000  # Convert to ms
    fps = 1000 / avg_time
    
    return {
        'avg_time_ms': avg_time,
        'fps': fps
    }


def benchmark_models(original_model: nn.Module, pruned_model: nn.Module,
                    input_shape: tuple, device: torch.device):
    """
    Benchmark original vs pruned model
    """
    print("\n" + "="*70)
    print("INFERENCE SPEED BENCHMARK")
    print("="*70)
    
    print("\nTesting original model...")
    orig_speed = test_inference_speed(original_model, input_shape, device)
    
    print("Testing pruned model...")
    pruned_speed = test_inference_speed(pruned_model, input_shape, device)
    
    print("\n⚡ Inference Speed:")
    print(f"  Original: {orig_speed['avg_time_ms']:.2f} ms ({orig_speed['fps']:.2f} FPS)")
    print(f"  Pruned:   {pruned_speed['avg_time_ms']:.2f} ms ({pruned_speed['fps']:.2f} FPS)")
    
    speedup = orig_speed['avg_time_ms'] / pruned_speed['avg_time_ms']
    print(f"  Speed-up: {speedup:.2f}x faster")


def save_pruning_report(original_model: nn.Module, pruned_model: nn.Module,
                       original_acc: float, pruned_acc: float,
                       filename: str = "pruning_report.txt"):
    """
    Save a comprehensive pruning report to a text file
    """
    with open(filename, 'w') as f:
        f.write("="*70 + "\n")
        f.write("DUAL-PRUNER PRUNING REPORT\n")
        f.write("="*70 + "\n\n")
        
        # Parameter counts
        orig_params = count_parameters(original_model)
        pruned_params = count_parameters(pruned_model)
        
        f.write("PARAMETER REDUCTION:\n")
        f.write(f"  Original Parameters: {orig_params['total']:,}\n")
        f.write(f"  Pruned Parameters:   {pruned_params['total']:,}\n")
        f.write(f"  Reduction:           {orig_params['total'] - pruned_params['total']:,} "
                f"({100 * (1 - pruned_params['total']/orig_params['total']):.2f}%)\n\n")
        
        # Memory
        orig_memory = (orig_params['total'] * 4) / (1024 ** 2)
        pruned_memory = (pruned_params['total'] * 4) / (1024 ** 2)
        
        f.write("MEMORY REDUCTION:\n")
        f.write(f"  Original Memory: {orig_memory:.2f} MB\n")
        f.write(f"  Pruned Memory:   {pruned_memory:.2f} MB\n")
        f.write(f"  Reduction:       {orig_memory - pruned_memory:.2f} MB "
                f"({100 * (1 - pruned_memory/orig_memory):.2f}%)\n\n")
        
        # Accuracy
        f.write("ACCURACY:\n")
        f.write(f"  Original Accuracy: {original_acc:.2f}%\n")
        f.write(f"  Pruned Accuracy:   {pruned_acc:.2f}%\n")
        f.write(f"  Accuracy Drop:     {original_acc - pruned_acc:.2f}%\n\n")
        
        # Sparsity
        pruned_sparsity = calculate_sparsity(pruned_model)
        f.write("SPARSITY:\n")
        f.write(f"  Overall Sparsity: {pruned_sparsity['overall']:.2f}%\n\n")
        
        f.write("LAYER-WISE SPARSITY:\n")
        for layer_name, sparsity in pruned_sparsity['by_layer'].items():
            f.write(f"  {layer_name:<40} {sparsity:>10.2f}%\n")
        
        f.write("\n" + "="*70 + "\n")
    
    print(f"\nPruning report saved to: {filename}")


def quick_test():
    """
    Quick test of utility functions
    """
    print("Testing utility functions...\n")
    
    # Create a simple test model
    class SimpleNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
            self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
            self.fc = nn.Linear(32 * 8 * 8, 10)
        
        def forward(self, x):
            x = torch.relu(self.conv1(x))
            x = torch.max_pool2d(x, 2)
            x = torch.relu(self.conv2(x))
            x = torch.max_pool2d(x, 2)
            x = x.view(x.size(0), -1)
            x = self.fc(x)
            return x
    
    model = SimpleNet()
    
    # Test parameter counting
    params = count_parameters(model)
    print(f"Total parameters: {params['total']:,}")
    
    # Test sparsity calculation
    sparsity = calculate_sparsity(model)
    print(f"Overall sparsity: {sparsity['overall']:.2f}%")
    
    # Create a "pruned" version by zeroing some weights
    pruned_model = SimpleNet()
    pruned_model.load_state_dict(model.state_dict())
    with torch.no_grad():
        pruned_model.conv1.weight[0:4] = 0  # Zero out some channels
    
    # Compare models
    compare_models(model, pruned_model)
    
    print("\n✅ Utility functions test completed!")


if __name__ == '__main__':
    quick_test()
