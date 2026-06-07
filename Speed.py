import torch
import time
from Dataset import test_loader
from KMUnet import CatheterKM_UNet, KM_UNet

def measure_inference_speed(model, device, input_size=(1, 1, 256, 256), num_warmup=250, num_runs=1000):
    model.eval()
    model.to(device)

    dummy_input = torch.randn(input_size).to(device)

    # Warm-up (GPU needs this to stabilize performance)
    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(dummy_input)

    torch.cuda.synchronize()

    # Timing
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)

    timings = []

    with torch.no_grad():
        for _ in range(num_runs):
            starter.record()
            _ = model(dummy_input)
            ender.record()

            torch.cuda.synchronize()
            curr_time = starter.elapsed_time(ender)
            timings.append(curr_time)

    mean_latency = sum(timings) / len(timings)  # ms
    fps = 1000.0 / mean_latency

    print(f"\n=== Inference Speed ===")
    print(f"Input size: {input_size}")
    print(f"Average latency: {mean_latency:.2f} ms")
    print(f"FPS: {fps:.2f}")

    return mean_latency, fps


def main():    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print("\nLoading model...")
    model = CatheterKM_UNet(
        num_classes=3,  # 3 classes (background + 2 foreground)
        input_channels=1,
        img_size=256,
        deep_supervision=True,
        embed_dims=[128, 160, 256]
    )
    
    model = model.to(device)
    print(f"✓ Model loaded successfully")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel Statistics:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    measure_inference_speed(model, device, input_size=(1, 1, 256, 256))



if __name__ == "__main__": 
    main()