# train_gan.py
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from helper_lib.model import get_model
from helper_lib.trainer import train_gan


def main():
    # 1. 准备 MNIST 数据
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),  # [0,1] -> [-1,1]
    ])

    train_dataset = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform,
    )
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

    # 2. 获取 GAN 模型
    gan_model = get_model("GAN", latent_dim=100)

    # 3. 定义损失函数（criterion）
    criterion = nn.BCELoss()

    # 4. 定义优化器（optimizer 字典，包含 G 和 D）
    device = "cuda" if torch.cuda.is_available() else "cpu"

    optimizer_G = torch.optim.Adam(
        gan_model.generator.parameters(),
        lr=2e-4,
        betas=(0.5, 0.999),
    )
    optimizer_D = torch.optim.Adam(
        gan_model.discriminator.parameters(),
        lr=2e-4,
        betas=(0.5, 0.999),
    )
    optimizer = {"G": optimizer_G, "D": optimizer_D}

    # 5. 训练 GAN —— 注意这里把 4 个参数都传进去了
    gan_model = train_gan(
        gan_model,
        train_loader,
        criterion,
        optimizer,
        device=device,
        epochs=5,   # 你可以改成 10 看效果更好
    )

    # 6. 保存训练好的生成器权重，给 FastAPI 用
    torch.save(gan_model.generator.state_dict(), "gan_generator_mnist.pt")
    print("✅ Training finished, model saved as gan_generator_mnist.pt")


if __name__ == "__main__":
    main()
