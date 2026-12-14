"""Download CIFAR-10, CIFAR-100, SVHN, MNIST and Fashion-MNIST into data/ in the layout that the runners read
(needs torchvision).  Usage: python experiments/download_data.py [root]"""
import os
import sys

from torchvision import datasets

root = sys.argv[1] if len(sys.argv) > 1 else 'data'
datasets.CIFAR10(os.path.join(root, 'cifar10'), download=True)
datasets.CIFAR100(os.path.join(root, 'cifar100'), download=True)
datasets.SVHN(os.path.join(root, 'svhn'), split='train', download=True)
datasets.SVHN(os.path.join(root, 'svhn'), split='test', download=True)
datasets.MNIST(os.path.join(root, 'mnist'), download=True)
datasets.FashionMNIST(os.path.join(root, 'fmnist'), download=True)
