import os
import torch
import torch.nn as nn
import torch.optim as optim
import argparse
from data_loader import get_train_loader, get_test_loader
from models.alexnet import AlexNet

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader = get_train_loader(args.batch_size)
    test_loader = get_test_loader(args.batch_size)

    model = AlexNet(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_samples = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)
        avg_loss = total_loss / total_samples
        print(f"Epoch [{epoch}/{args.epochs}] - Loss: {avg_loss:.4f}")

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    torch.save(model.state_dict(), args.save_path)
    print(f"Model checkpoint saved to {args.save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train AlexNet on CIFAR-10 ANN.")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save_path", type=str, default="checkpoints/ann.pth")
    args = parser.parse_args()
    train(args)
