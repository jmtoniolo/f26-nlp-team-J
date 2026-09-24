import torch

def main():
    print(f"torch version: {torch.__version__}")
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"

    print(f"device: {device}")

    x = torch.rand(3, 3, device=device)
    print(x @ x.T) #quick check to make sure device check and torch and numpy are working as expected

if __name__ == "__main__":
    main()
