# Data

The experiments use four standard image datasets, read from `data/` in the layout of `torchvision`:

```text
data/
├── cifar10/cifar-10-batches-py/        data_batch_1 ... data_batch_5, test_batch
├── cifar100/cifar-100-python/          train, test
├── mnist/MNIST/raw/                    train-images-idx3-ubyte, ... (uncompressed)
└── fmnist/FashionMNIST/raw/            train-images-idx3-ubyte, ... (uncompressed)
```

Download all four with

```bash
python -m pip install torchvision
python experiments/download_data.py            # or: python experiments/download_data.py /path/to/data
```

and pass `--root /path/to/data` to the experiment scripts if the data live elsewhere. The datasets are not tracked in
this repository.
