"""
train.py
Trains a perceptron on a chosen logic gate and saves it to disk
so the Streamlit app can load it without retraining.

Usage:
    python train.py --gate OR
    python train.py --gate AND --epochs 2000 --lr 0.05
"""

import argparse
import torch

from gate_model import train_model, get_weights_bias


def main():
    parser = argparse.ArgumentParser(description="Train a perceptron on a logic gate.")
    parser.add_argument("--gate", choices=["AND", "OR"], default="OR")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--out", default=None, help="Output .pt path")
    args = parser.parse_args()

    model, losses = train_model(args.gate, epochs=args.epochs, lr=args.lr)

    w1, w2, b = get_weights_bias(model)
    print(f"Trained on {args.gate} gate for {args.epochs} epochs (lr={args.lr})")
    print(f"Final loss: {losses[-1]:.6f}")
    print(f"Learned weights: w1={w1:.4f}, w2={w2:.4f}, bias={b:.4f}")

    out_path = args.out or f"perceptron_{args.gate}.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "gate": args.gate,
            "epochs": args.epochs,
            "lr": args.lr,
            "final_loss": losses[-1],
        },
        out_path,
    )
    print(f"Saved model to {out_path}")


if __name__ == "__main__":
    main()
