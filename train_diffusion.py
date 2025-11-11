# train_diffusion.py
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from helper_lib.model import get_model
from helper_lib.trainer import train_diffusion


def main():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = get_model("Diffusion", img_channels=1, img_size=28)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)

    model = train_diffusion(model, loader, criterion, optimizer, device=device, epochs=5)

    torch.save(model.state_dict(), "diffusion_mnist.pt")
    print("✅ Diffusion model saved to diffusion_mnist.pt")


if __name__ == "__main__":
    main()
