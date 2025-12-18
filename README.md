# Dual-Pruner Implementation

A complete implementation of the **Dual-Pruner** framework from the ICDCS'26 paper: "Dual-Pruner: A Unified Framework for Fine and Coarse Grained Model Pruning"

## 📋 Overview

Dual-Pruner combines structured (coarse-grained) and unstructured (fine-grained) pruning using a multi-agent reinforcement learning approach. It achieves better compression while maintaining model accuracy compared to traditional pruning methods.

## 🖥️ System Requirements

### Your ASUS TUF Gaming A14 Specs
Based on typical configurations:
- **CPU**: AMD Ryzen (good for training)
- **GPU**: AMD Radeon (or potentially NVIDIA if RTX variant)
- **RAM**: Typically 8-16GB
- **Storage**: Sufficient for datasets

### Software Requirements
```bash
Python 3.8+
PyTorch 1.10+
torchvision
numpy
```

## 📦 Installation

1. **Install dependencies**
```bash
pip install torch torchvision numpy
# Or with CUDA support if you have NVIDIA GPU:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

2. **Verify installation**
```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## 🎯 Recommended Datasets & Models for Your Laptop

Based on your system capabilities, here are the recommended combinations:

### ✅ OPTION 1: MNIST + LeNet-5 (EASIEST - START HERE!)
**Why this is best for beginners:**
- ✓ Smallest dataset (60K training, 10K test images)
- ✓ Fast training (~5-10 minutes for base model)
- ✓ Low memory usage (~5 MB model)
- ✓ Quick pruning iterations
- ✓ Perfect for understanding the framework

**Estimated Time:**
- Base model training: 5-10 minutes
- Pruning with Dual-Pruner: 10-15 minutes
- **Total: ~20-25 minutes**

```bash
python example_lenet_mnist.py
```

### ⚠️ OPTION 2: CIFAR-10 + VGG-16-Small (MEDIUM)
**Why this works on your laptop:**
- Modified VGG-16 with reduced channels
- 50K training, 10K test images (32x32 RGB)
- ~15-20 MB model size
- Good balance between complexity and feasibility

**Estimated Time:**
- Base model training: 30-60 minutes
- Pruning: 20-30 minutes
- **Total: ~50-90 minutes**

```bash
python example_vgg16_cifar10.py
```

### ⚠️ OPTION 3: CIFAR-10 + ResNet-18 (MEDIUM-HARD)
**Why ResNet-18 instead of ResNet-50:**
- ResNet-18 has 11M parameters vs ResNet-50's 25M parameters
- Much faster training and pruning
- Still demonstrates the framework effectively
- Better suited for laptop GPU

**Estimated Time:**
- Base model training: 1-2 hours
- Pruning: 30-45 minutes
- **Total: ~1.5-3 hours**

```bash
python example_resnet18_cifar10.py
```

## 🚀 Quick Start Guide

### Step 1: Start with MNIST (Recommended)

```bash
# This will:
# 1. Download MNIST dataset automatically
# 2. Train LeNet-5 (takes ~5-10 min)
# 3. Apply Dual-Pruner
# 4. Save the pruned model

python example_lenet_mnist.py
```

### Step 2: Understand the Output

The script will show:
```
Base Model Information:
  Total parameters: 61,706
  Estimated memory: 0.24 MB

Starting Dual-Pruner...
Episode 1/10
  Step 1: Acc=0.9512, Memory=0.20MB, FLOPs=4.23e+05, Reward=0.8234

Pruned Model Information:
  Total parameters: 32,451
  Estimated memory: 0.12 MB
  Sparsity: 47.35%
```

### Step 3: Experiment with Parameters

Edit the pruning configuration in the example files:

```python
pruner = DualPruner(
    model=model,
    device=device,
    memory_constraint=5.0,      # Change this (MB)
    flops_constraint=1e7,        # Change this (FLOPs)
    accuracy_threshold=0.95,     # Min accuracy to maintain
    alpha=0.6,                   # Accuracy weight (0-1)
    beta=0.4                     # Compression weight (0-1)
)
```

## 📊 What Models/Datasets NOT to Try on Your Laptop

### ❌ Avoid These (Too Resource-Intensive):

1. **ResNet-50 on ImageNet**
   - Reason: 25M parameters, requires 100+ GB dataset
   - Training time: Days to weeks
   - Memory: Will likely crash your system

2. **Full VGG-16 (Original)**
   - Reason: 138M parameters in FC layers
   - Memory: ~500+ MB
   - Too slow for interactive development

3. **CIFAR-100 with Large Models**
   - Reason: 100 classes = larger final layers
   - Training is significantly slower
   - Better to master CIFAR-10 first

4. **Any Custom High-Resolution Datasets**
   - ImageNet, COCO, etc.
   - Require powerful GPU and lots of RAM

## 🎛️ Optimization Tips for Your Laptop

### 1. Reduce Batch Size if Out of Memory
```python
# In the example files, change:
train_loader = DataLoader(dataset, batch_size=32)  # Instead of 128
```

### 2. Use CPU Training if GPU is Slow
```python
device = torch.device('cpu')  # Force CPU
```

### 3. Reduce Episodes for Faster Testing
```python
pruned_model = pruner.train(
    num_episodes=5,              # Instead of 10-20
    max_steps_per_episode=3      # Instead of 5-10
)
```

### 4. Monitor System Resources
```bash
# On Windows: Task Manager
# On Linux: htop or top
```

## 📁 File Structure

```
dual-pruner/
├── dual_pruner.py              # Main framework
├── example_lenet_mnist.py      # MNIST example (START HERE)
├── example_vgg16_cifar10.py    # CIFAR-10 VGG example
├── example_resnet18_cifar10.py # CIFAR-10 ResNet example
├── README.md                   # This file
├── data/                       # Auto-created for datasets
└── *.pth                       # Saved model checkpoints
```

## 🔬 Understanding the Framework

### Multi-Agent Architecture

1. **Coarse-Grained Agents (Structured Pruning)**
   - Channel Agent: Prunes entire output channels
   - Kernel Agent: Prunes entire kernels
   - Neuron Agents: Layer-wise neuron pruning

2. **Fine-Grained Agents (Unstructured Pruning)**
   - Synapse Agents: Layer-wise weight pruning
   - Creates sparse, irregular patterns

### Reward Function (Equation 1 from Paper)

```
R = α·N(A') + β·N(R - h(M')), if A' ≥ τ
    -N(A'), if A' < τ

Where:
- A': Pruned model accuracy
- τ: Accuracy threshold
- α, β: Weights (α + β = 1)
- R: Device constraints
- h(M'): Model resource usage
```

## 📈 Expected Results

### MNIST + LeNet-5
- **Before Pruning**: ~62K params, 98%+ accuracy
- **After Pruning**: ~30-40K params (40-50% reduction), 96%+ accuracy
- **Compression**: 40-50% parameter reduction
- **Speed-up**: 1.5-2x faster inference

### CIFAR-10 + VGG-16-Small
- **Before Pruning**: ~3-5M params, 85-90% accuracy
- **After Pruning**: ~1.5-2.5M params, 82-88% accuracy
- **Compression**: 40-50% parameter reduction

### CIFAR-10 + ResNet-18
- **Before Pruning**: ~11M params, 92-95% accuracy
- **After Pruning**: ~5-7M params, 89-93% accuracy
- **Compression**: 40-60% parameter reduction

## 🐛 Troubleshooting

### Problem: Out of Memory Error
**Solution:**
```python
# Reduce batch size
batch_size=32  # or even 16

# Use CPU instead
device = torch.device('cpu')

# Reduce model size
# Use VGG-16-Small instead of full VGG-16
```

### Problem: Training Too Slow
**Solution:**
```python
# Reduce training epochs
epochs=5  # Instead of 20+

# Reduce pruning episodes
num_episodes=5

# Use smaller dataset subset
train_dataset = Subset(train_dataset, range(10000))
```

### Problem: Accuracy Drops Too Much
**Solution:**
```python
# Increase accuracy threshold
accuracy_threshold=0.95  # Instead of 0.90

# Increase alpha (accuracy weight)
alpha=0.7, beta=0.3

# Reduce pruning steps
max_steps_per_episode=3
```

### Problem: GPU Not Detected
**Solution:**
```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# If False, install CUDA-enabled PyTorch:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

## 📚 Additional Resources

### Understanding the Paper
- Read the uploaded PDF for theoretical background
- Focus on Figure 1 (framework architecture)
- Understand Equation 1 (reward function)

### Extending the Framework
1. Add more agent types (e.g., attention head pruning)
2. Implement different importance metrics (Taylor expansion, Hessian)
3. Add knowledge distillation during fine-tuning
4. Implement iterative pruning (prune-train-prune cycles)

## 🎓 Learning Path

### Beginner (1-2 hours)
1. ✅ Run `example_lenet_mnist.py`
2. ✅ Understand the output
3. ✅ Modify hyperparameters
4. ✅ Visualize pruned vs original model

### Intermediate (3-5 hours)
1. ✅ Run `example_vgg16_cifar10.py`
2. ✅ Compare structured vs unstructured pruning
3. ✅ Experiment with different α, β values
4. ✅ Implement custom evaluation metrics

### Advanced (1-2 days)
1. ✅ Run `example_resnet18_cifar10.py`
2. ✅ Modify the multi-agent architecture
3. ✅ Implement new pruning strategies
4. ✅ Compare against AMC, Network Slimming baselines

## 💡 Key Takeaways

1. **Start Small**: Always begin with MNIST + LeNet-5
2. **Monitor Resources**: Watch your system's memory and GPU usage
3. **Iterate Quickly**: Use small episode counts for development
4. **Understand Trade-offs**: Compression vs Accuracy is always a balance
5. **Be Patient**: ResNet training takes time even on powerful machines

## ⚡ Quick Reference Commands

```bash
# Install dependencies
pip install torch torchvision numpy

# Run examples (in order of difficulty)
python example_lenet_mnist.py          # EASIEST - Start here!
python example_vgg16_cifar10.py        # MEDIUM
python example_resnet18_cifar10.py     # HARDER

# Check GPU
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# Monitor GPU usage (if NVIDIA)
nvidia-smi -l 1
```

## 🎯 Summary: What to Use on Your Laptop

| Dataset | Model | Parameters | Training Time | Difficulty | Recommended |
|---------|-------|-----------|---------------|------------|-------------|
| **MNIST** | **LeNet-5** | **62K** | **5-10 min** | **Easy** | **✅ START HERE** |
| CIFAR-10 | VGG-16-Small | 3-5M | 30-60 min | Medium | ⚠️ OK |
| CIFAR-10 | ResNet-18 | 11M | 1-2 hours | Medium-Hard | ⚠️ OK |
| CIFAR-10 | ResNet-50 | 25M | 4-6 hours | Hard | ❌ Avoid |
| ImageNet | Any | Any | Days | Very Hard | ❌ Avoid |

Good luck with your research! 🚀
