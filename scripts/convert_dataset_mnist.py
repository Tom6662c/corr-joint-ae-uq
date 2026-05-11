# %%
import torchvision

dataset_dir = "~/datasets"

train_set = torchvision.datasets.MNIST(
    root=dataset_dir,
    download=True,
    train=True,
)
test_set = torchvision.datasets.MNIST(
    root=dataset_dir,
    download=True,
    train=False,
)

list(train_set)
list(test_set)
