import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import random
from itertools import islice
from KMUnet import KM_UNet
from Unet import U_net
from Dataset import test_loader

def compute_metrics(model, dataloader, device):
    model.eval()
    
    tp = np.zeros(3)  # True Positives
    fp = np.zeros(3)  # False Positives
    fn = np.zeros(3)  # False Negatives
    total_correct = 0
    total_pixels = 0
    
    print("\nComputing metrics...")
    with torch.no_grad():
        for images, targets, _, _ in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            targets = targets.to(device)
            
            # Get the mdoel results 
            outputs = model(images)
            outputs = F.softmax(outputs, dim=1)
            
            # Get predicted class for each pixel
            pred_classes = torch.argmax(outputs, dim=1) 

            # For each class
            for c in range(3):
                pred_c = (pred_classes == c).flatten().cpu().numpy()
                target_c = (targets == c).flatten().cpu().numpy()
                
                tp[c] += np.sum((pred_c == 1) & (target_c == 1))
                fp[c] += np.sum((pred_c == 1) & (target_c == 0))
                fn[c] += np.sum((pred_c == 0) & (target_c == 1))
            
            # Compute overall pixel accuracy (excluding background)
            mask = targets != 0
            total_correct += (pred_classes[mask] == targets[mask]).sum().item()
            total_pixels += mask.sum().item()
    
    # Epsilon to avoid division by zero
    eps = 1e-6
    
    dice_per_class = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    
    # Dice score (excluding background)
    dice_score = np.mean(dice_per_class[1:]) * 100
    
    iou_per_class = (tp + eps) / (tp + fp + fn + eps)
    
    # Mean IoU (all classes)
    jaccard_index = np.mean(iou_per_class) * 100
    
    # Mean IoU (excluding background)
    miou = np.mean(iou_per_class[1:]) * 100
    
    # Accuracy = Correct Pixels / Total Pixels
    accuracy = (total_correct / total_pixels) * 100
    
    return {
        'dice_score': dice_score,
        'jaccard_index': jaccard_index,
        'miou': miou,
        'accuracy': accuracy,
        'dice_class_0': dice_per_class[0] * 100,  # Background
        'dice_class_1': dice_per_class[1] * 100,  # Foreground class 1
        'dice_class_2': dice_per_class[2] * 100,  # Foreground class 2
        'iou_class_0': iou_per_class[0] * 100,
        'iou_class_1': iou_per_class[1] * 100,
        'iou_class_2': iou_per_class[2] * 100
    }


def print_table(metrics):
    print("\n" + "=" * 90)
    print("TEST RESULTS!")
    print("=" * 90)

    print("\n" + "=" * 90)
    print(f"{'Model':<15} {'Dice Score':<15} {'Jaccard Index':<18} {'mIoU':<15} {'Accuracy':<15}")
    
    print("-" * 90)
    
    # Your model
    print(f"{'Your model':<15} {metrics['dice_score']:<15.2f} {metrics['jaccard_index']:<18.2f} "
          f"{metrics['miou']:<15.2f} {metrics['accuracy']:<15.2f}")
    
    print("=" * 90)
    
    # Per-class breakdown 
    print("\n" + "=" * 90)
    print("PER-CLASS METRICS:")
    print("-" * 90)
    print(f"{'Class':<15} {'Dice Score':<15} {'IoU':<15}")
    print("-" * 90)
    print(f"{'Background':<15} {metrics['dice_class_0']:<15.2f} {metrics['iou_class_0']:<15.2f}")
    print(f"{'Class 1':<15} {metrics['dice_class_1']:<15.2f} {metrics['iou_class_1']:<15.2f}")
    print(f"{'Class 2':<15} {metrics['dice_class_2']:<15.2f} {metrics['iou_class_2']:<15.2f}")
    print("=" * 90)


def visualize_predictions(model, data_loader, device, num_samples=4, save_path="predictions"):
    model.eval()

    # Get a random batch
    rand = random.randint(0, len(data_loader) - 1)
    images, masks, _, _ = next(islice(data_loader, rand, None))

    images = images.to(device)
    model = model.to(device)

    # Get predictions
    with torch.no_grad():
        outputs = model(images)
        outputs = F.softmax(outputs, dim=1)
        preds = torch.argmax(outputs.cpu(), dim=1)

    # Move to CPU for visualization
    images = images.cpu()
    masks = masks.cpu()
    preds = preds.cpu()

    # Create figure
    fig, axes = plt.subplots(num_samples, 4, figsize=(18, 4 * num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for idx in range(num_samples):
        # Original image
        img = images[idx].permute(1, 2, 0).numpy()
        axes[idx, 0].imshow(img)
        axes[idx, 0].set_title('Original Image')
        axes[idx, 0].axis('off')

        # Ground truth mask
        gt_mask = masks[idx].numpy()
        gt = np.zeros((gt_mask.shape[0], gt_mask.shape[1], 3))
        gt[gt_mask == 1] = [1, 0, 0]
        gt[gt_mask == 2] = [0, 1, 0]

        axes[idx, 1].imshow(gt)
        axes[idx, 1].set_title('Ground Truth\n(Red: Catheter, Green: Guidewire)')
        axes[idx, 1].axis('off')

        # Predicted mask 
        pred_mask = preds[idx]
        pred = np.zeros((pred_mask.shape[0], pred_mask.shape[1], 3))
        pred[pred_mask == 1] = [1, 0, 0]
        pred[pred_mask == 2] = [0, 1, 0]
        axes[idx, 2].imshow(pred)
        axes[idx, 2].set_title('Prediction\n(Red: Catheter, Green: Guidewire)')
        axes[idx, 2].axis('off')

        # Overlay on original image
        overlay = np.clip(img + 0.5 * pred, 0, 1)
        axes[idx, 3].imshow(overlay)
        axes[idx, 3].set_title('Overlay on Image')
        axes[idx, 3].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {save_path}")
    
    plt.close()


def main():
    # Configuration
    dataset_root = "Dataset"
    ######################
    model_path = "kmunnet.pth"  # Path to the model 
    ######################
    batch_size = 8
    image_size = (256, 256)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load test data
    print("\nLoading test data...")
    test_set = test_loader(
        dataset_root=dataset_root,
        batch_size=batch_size,
        image_size=image_size,
        num_workers=2
    )
    print(f"Loaded test data!")
    
    # Load model
    print("\nLoading model...")
    model = KM_UNet(
        input_channels=1,
        num_classes=3,
        embed_dims=[128, 160, 256]
    )
    
    # Load checkpoint
    try:
        checkpoint = torch.load(model_path, map_location=device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
            print(f" Loaded model weights")
    except FileNotFoundError:
        print(f"Error: Model file '{model_path}' not found!")
        print("Please ensure you have trained the model and saved it.")
        return
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    model = model.to(device)
    print(f"Model loaded successfully!")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel Statistics:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    # Compute metrics
    metrics = compute_metrics(model, test_set, device)
    
    # Print results
    print_table(metrics)

    visualize_predictions(model, test_set, device=device)
    
    # Save to file
    with open('evaluation_results.txt', 'w') as f:
        f.write("Model Evaluation Results\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Dice Score:       {metrics['dice_score']:.2f}%\n")
        f.write(f"Jaccard Index:    {metrics['jaccard_index']:.2f}%\n")
        f.write(f"mIoU:             {metrics['miou']:.2f}%\n")
        f.write(f"Accuracy:         {metrics['accuracy']:.2f}%\n\n")
        f.write("Per-Class Metrics:\n")
        f.write(f"  Background Dice: {metrics['dice_class_0']:.2f}%\n")
        f.write(f"  Background IoU:  {metrics['iou_class_0']:.2f}%\n")
        f.write(f"  Class 1 Dice:    {metrics['dice_class_1']:.2f}%\n")
        f.write(f"  Class 1 IoU:     {metrics['iou_class_1']:.2f}%\n")
        f.write(f"  Class 2 Dice:    {metrics['dice_class_2']:.2f}%\n")
        f.write(f"  Class 2 IoU:     {metrics['iou_class_2']:.2f}%\n")
    
    print("\n Results saved to evaluation_results.txt")


if __name__ == "__main__":
    main()