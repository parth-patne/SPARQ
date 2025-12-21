import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, DistributedSampler
from config import config

def get_data_loaders(batch_size=None, test_batch_size=None, distributed=False, augment=True):
    
    train_batch_size = batch_size if batch_size is not None else config["batch_size"]
    eval_batch_size = test_batch_size if test_batch_size is not None else config["test_batch_size"]
    
    if augment:
        train_transform = transforms.Compose([
            transforms.RandomRotation(10),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))  
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))  
        ])
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  
    ])
    
    train_dataset = torchvision.datasets.MNIST(
        root=config["data_path"],
        train=True,
        download=True,
        transform=train_transform
    )
    
    test_dataset = torchvision.datasets.MNIST(
        root=config["data_path"],
        train=False,
        download=True,
        transform=test_transform
    )
    
    train_sampler = None
    test_sampler = None
    
    if distributed:
        train_sampler = DistributedSampler(train_dataset)
        test_sampler = DistributedSampler(test_dataset, shuffle=False)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=4,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        sampler=test_sampler,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, test_loader

def get_calibration_loader(num_batches=None):
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  
    ])
    
    calib_dataset = torchvision.datasets.MNIST(
        root=config["data_path"],
        train=True,
        download=True,
        transform=transform
    )
    
    if num_batches is not None:
        calib_size = num_batches * config["batch_size"]
        indices = torch.randperm(len(calib_dataset))[:calib_size]
        calib_dataset = torch.utils.data.Subset(calib_dataset, indices)
    
    calib_loader = DataLoader(
        calib_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    return calib_loader