import argparse
import time
import numpy as np
import torch
from rfdetr import RFDETRMedium, RFDETRNano
from rfdetr.util.misc import nested_tensor_from_tensor_list

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser("RF-DETR Latency Benchmark")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint (to load correct architecture)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--resolution", type=int, default=640)
    parser.add_argument("--num_runs", type=int, default=100, help="Number of passes to average")
    parser.add_argument("--scale", type=str, default="nano", choices=["nano", "medium"])
    parser.add_argument("--fusion", action="store_true")
    args = parser.parse_args()

    # 1. Setup Device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"🚀 Benchmarking on: {device}")

    # 2. Load Model
    # We load the model exactly as you did to ensure the architecture matches
    if args.scale == "medium":
        trainer = RFDETRMedium(device=str(device), pretrain_weights=args.checkpoint, fusion=args.fusion)
    else:
        trainer = RFDETRNano(device=str(device), pretrain_weights=args.checkpoint, fusion=args.fusion)
    
    model = trainer.model.model.to(device)
    model.eval()

    # Optional: Load weights to be safe, though for speed purely architecture matters
    print(f"Loading weights from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if 'ema_model' in checkpoint:
        new_state_dict = {k.replace('module.', ''): v for k, v in checkpoint['ema_model'].items()}
        model.load_state_dict(new_state_dict, strict=True)
    
    # 3. Create Dummy Input
    # We simulate 'batch_size' images of size 'resolution x resolution'
    # This isolates model speed from disk I/O speed.
    print(f"Creating dummy input: Batch={args.batch_size}, Res={args.resolution}x{args.resolution}")
    dummy_images = [torch.randn(3, args.resolution, args.resolution) for _ in range(args.batch_size)]
    
    # Convert to NestedTensor just like in your training loop
    samples = nested_tensor_from_tensor_list([im.to(device) for im in dummy_images])

    # 4. Warm-up Phase
    # Run the model 50 times to compile CUDA kernels and wake up the GPU
    print("🔥 Warming up GPU (50 iterations)...")
    for _ in range(50):
        _ = model(samples)
    torch.cuda.synchronize() # Wait for warm-up to finish

    # 5. Timing Loop
    print(f"⏱️  Starting benchmark ({args.num_runs} runs)...")
    timings = []
    
    for i in range(args.num_runs):
        # Sync before start
        torch.cuda.synchronize()
        start = time.perf_counter()
        
        # --- Inference ---
        _ = model(samples)
        # -----------------
        
        # Sync after end
        torch.cuda.synchronize()
        end = time.perf_counter()
        
        timings.append((end - start) * 1000) # Convert to milliseconds

    # 6. Calculate Statistics
    timings = np.array(timings)
    avg_time = np.mean(timings)
    std_time = np.std(timings)
    min_time = np.min(timings)
    max_time = np.max(timings)
    fps = (1000 / avg_time) * args.batch_size

    # 7. Report
    print("\n" + "="*40)
    print(f"RESULTS: {args.scale.upper()} @ {args.resolution}x{args.resolution} (BS={args.batch_size})")
    print("="*40)
    print(f"Average Latency : {avg_time:.4f} ms ± {std_time:.4f} ms")
    print(f"Min / Max       : {min_time:.4f} ms / {max_time:.4f} ms")
    print(f"Throughput      : {fps:.2f} FPS")
    print("="*40 + "\n")

if __name__ == "__main__":
    main()