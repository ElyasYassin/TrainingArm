"""
Extract weights from a trained SB3 (PPO) or sb3_contrib (RecurrentPPO) model.

Usage:
    python extract_weights.py --model scripts/MLP-seed-1-final.zip --out weights/MLP-seed-1.npy
    python extract_weights.py --model scripts/RNN-seed-1-final.zip --out weights/RNN-seed-1.npy
    python extract_weights.py --model scripts/RNN-seed-1-final.zip  # defaults to <model_name>_weights.npy
"""

import argparse
import os
import numpy as np


def load_model(model_path):
    """Load PPO or RecurrentPPO from a .zip file, auto-detecting the type."""
    # Try RecurrentPPO first (it will fail fast if the zip isn't one)
    try:
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO.load(model_path, device="cpu")
        return model, "RecurrentPPO"
    except Exception:
        pass

    from stable_baselines3 import PPO
    model = PPO.load(model_path, device="cpu")
    return model, "PPO"


def extract_weights(model, model_type):
    """
    Return a dict mapping layer name -> numpy array.

    For PPO (MLP):
        mlp_extractor.policy_net.{0,2,...}  — FC layers (weight + bias)
        action_net                           — final action head
        value_net                            — final value head

    For RecurrentPPO (LSTM):
        lstm_actor.*                         — LSTM weight_ih, weight_hh, bias_ih, bias_hh
        mlp_extractor.policy_net.*           — post-LSTM FC layers
        action_net / value_net
    """
    state_dict = model.policy.state_dict()
    return {name: param.detach().cpu().numpy() for name, param in state_dict.items()}


def print_summary(weights, model_type):
    print(f"\nModel type : {model_type}")
    print(f"{'Layer':<55} {'Shape'}")
    print("-" * 75)
    for name, arr in weights.items():
        print(f"{name:<55} {str(arr.shape)}")
    print(f"\nTotal parameters: {sum(a.size for a in weights.values()):,}")


def main():
    parser = argparse.ArgumentParser(description="Extract weights from a trained SB3 model.")
    parser.add_argument("--model", required=True, help="Path to the .zip model file")
    parser.add_argument("--out", default=None, help="Output .npy file path (default: <model_name>_weights.npy)")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        raise FileNotFoundError(f"Model not found: {args.model}")

    out_path = args.out
    if out_path is None:
        base = os.path.splitext(os.path.basename(args.model))[0]
        out_path = os.path.join(os.path.dirname(args.model), f"{base}_weights.npy")

    print(f"Loading model: {args.model}")
    model, model_type = load_model(args.model)

    weights = extract_weights(model, model_type)
    print_summary(weights, model_type)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.save(out_path, weights)
    print(f"\nWeights saved to: {out_path}")
    print("Load with: weights = np.load('...', allow_pickle=True).item()")


if __name__ == "__main__":
    main()
