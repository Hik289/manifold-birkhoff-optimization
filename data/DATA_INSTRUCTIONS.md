# Data

The experiments use five standard image datasets, read from `data/` in the layout of `torchvision`:

```text
data/
├── cifar10/cifar-10-batches-py/        data_batch_1 ... data_batch_5, test_batch
├── cifar100/cifar-100-python/          train, test
├── svhn/                               train_32x32.mat, test_32x32.mat
├── mnist/MNIST/raw/                    train-images-idx3-ubyte, ... (uncompressed)
└── fmnist/FashionMNIST/raw/            train-images-idx3-ubyte, ... (uncompressed)
```

Download all five with

```bash
python -m pip install torchvision
python experiments/download_data.py            # or: python experiments/download_data.py /path/to/data
```

and pass `--root /path/to/data` to the runner if the data live elsewhere. The frozen classifiers are trained by the
first run of each dataset and cached in `checkpoints/` (`--ckpt` to change it). Neither the datasets nor the
classifiers are tracked in this repository.
