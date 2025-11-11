import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split


def loadData(filedir='data_folder', batch_size=200):
    """
    Load fungi dataset and return train/validation datasets and dataloaders.

    Parameters:
        filedir (str): Path to the trainval dataset folder

    Returns:
        train_dataset: Training dataset (90% of images, with augmentation)
        val_dataset: Validation dataset (10% of images, with basic transforms)
        train_dataloader: DataLoader for training dataset
        val_dataloader: DataLoader for validation dataset
    """
    g = torch.Generator().manual_seed(42)

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                     std=[0.229, 0.224, 0.225])

    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomResizedCrop(
            224,
            scale=(0.6, 1.0),      
            ratio=(0.8, 1.25)      
        ),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.3),  
        transforms.RandomAffine(
            degrees=10,            
            translate=(0.05, 0.05),
            scale=(0.95, 1.05)
        ),
        transforms.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2, hue=0.03
        ),                          
        transforms.ToTensor(),
        normalize,
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),   # evaluate by keeping the aspect ratio and central cropping is the convention
        transforms.ToTensor(),
        normalize,
    ])

    # base dataset without transform (just to get paths and labels)
    base = datasets.ImageFolder(root=filedir)
    n = len(base)

    # stratified split based on labels
    indices = list(range(n))
    labels = [s[1] for s in base.samples]  # class indices

    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.1,                # 90% train, 10% val
        stratify=labels,
        random_state=42
    )

    # prepare ImageFolder with different transformations
    train_ds_full = datasets.ImageFolder(root=filedir, transform=train_transform)
    val_ds_full   = datasets.ImageFolder(root=filedir, transform=val_transform)

    # make subsets with stratified indices
    train_dataset = Subset(train_ds_full, train_idx)
    val_dataset   = Subset(val_ds_full, val_idx)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=0, pin_memory=True, generator=g
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=0, pin_memory=True
    )

    return train_dataset, val_dataset, train_loader, val_loader