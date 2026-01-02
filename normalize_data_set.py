from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
from PIL import Image

transform = transforms.Compose([
    transforms.Grayscale(1),
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])



train_dataset = datasets.ImageFolder(
    root="dataset_clahe",
    transform=transforms.Compose([
        transforms.Grayscale(1),
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
)


train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)

print("✅ Dataset cargado y normalizado correctamente")
print("Total de imágenes:", len(train_dataset))
