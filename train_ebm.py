# train_ebm.py
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from helper_lib.model import get_model
from helper_lib.trainer import train_energy_based


def main():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model("EnergyBased", img_channels=1, img_size=28)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    model = train_energy_based(model, loader, optimizer, device=device, epochs=5)

    torch.save(model.state_dict(), "ebm_mnist.pt")
    print("✅ EBM model saved to ebm_mnist.pt")


if __name__ == "__main__":
    main()
