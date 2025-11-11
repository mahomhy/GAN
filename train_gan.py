# train_gan.py
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from helper_lib.model import get_model
from helper_lib.trainer import train_gan


def main():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    dataset = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    gan_model = get_model("GAN", latent_dim=100)

    criterion = nn.BCELoss()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    optimizer_G = torch.optim.Adam(gan_model.generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optimizer_D = torch.optim.Adam(gan_model.discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))
    optimizer = {"G": optimizer_G, "D": optimizer_D}

    gan_model = train_gan(gan_model, loader, criterion, optimizer, device=device, epochs=5)

    torch.save(gan_model.generator.state_dict(), "gan_generator_mnist.pt")
    print("✅ GAN saved to gan_generator_mnist.pt")


if __name__ == "__main__":
    main()
