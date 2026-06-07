import random
from itertools import islice
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from Dataset import train_loader, test_loader
from Loss import FocalDiceLoss
from KMUnet import KM_UNet, ModifiedKM_UNet
from Unet import U_net
from Transunet import TransUnet


def train_model(model, train_set, val_set, num_epochs=50, device=None, save_path=None, 
                learning_rate=0.0001, weight_decay=1e-4, gradient_clip=1.0, focal_alpha=None, deep_supervision=False):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    focal_alpha = focal_alpha.to(device)
    print(f"Training on {device}!")
    
    criterion = FocalDiceLoss(alpha=focal_alpha, deep_supervision=deep_supervision)
    
    # Use AdamW with weight decay for better stability
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=learning_rate,
        weight_decay=weight_decay
    )
    
    # Cosine annealing scheduler for smooth learning rate decay
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, 
        T_0=20
    )

    best_val_loss = float("inf")
    train_losses = []
    val_losses = []
    
    # For early stopping
    patience = 30
    patience_counter = 0

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        nan_detected = False

        training_bar = tqdm(train_set, desc=f"Epoch {epoch + 1}/{num_epochs} [Train]")
        for batch_idx, (images, masks, skel_gt, dist_gt) in enumerate(training_bar):
            images = images.to(device)
            masks = masks.to(device)
            skel_gt = skel_gt.to(device)
            dist_gt = dist_gt.to(device)
        
            outputs = model(images, training=True)
    
            loss = criterion(outputs, masks, skel_gt=skel_gt, dist_gt=dist_gt)
            
            # Check for NaN
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"\nNaN/Inf detected at batch {batch_idx}! Skipping batch...")
                nan_detected = True
                continue

            # Backward pass with gradient clipping
            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping to prevent explosion
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip)
            
            # Check gradients for NaN
            valid_gradients = True
            for name, param in model.named_parameters():
                if param.grad is not None:
                    if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                        print(f"\nNaN/Inf gradient in {name}!")
                        valid_gradients = False
                        break
            
            if not valid_gradients:
                optimizer.zero_grad()
                continue
            
            optimizer.step()

            train_loss += loss.item()
            training_bar.set_postfix(
                loss=f"{loss.item():.4f}",
                lr=f"{optimizer.param_groups[0]['lr']:.6f}"
            )

        if nan_detected:
            print("\nNaN detected during training!")
            break

        avg_train_loss = train_loss / len(train_set)
        train_losses.append(avg_train_loss)
        
        if np.isnan(avg_train_loss):
            print("\nTraining diverged (NaN loss). Stopping training.")
            break

        # Validation phase
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            validation_bar = tqdm(val_set, desc=f"Epoch {epoch + 1}/{num_epochs} [Val]")
            for images, masks, *_ in validation_bar:
                images = images.to(device)
                masks = masks.to(device)

                outputs = model(images)
                loss = criterion(outputs, masks)
                
                if not (torch.isnan(loss) or torch.isinf(loss)):
                    val_loss += loss.item()
                    validation_bar.set_postfix(loss=f"{loss.item():.4f}")

        avg_val_loss = val_loss / len(val_set)
        val_losses.append(avg_val_loss)
        
        if np.isnan(avg_val_loss):
            print("\nValidation diverged (NaN loss). Stopping training.")
            break

        # Update learning rate
        scheduler.step()

        print(f"Epoch [{epoch + 1}/{num_epochs}], "
              f"Train Loss: {avg_train_loss:.4f}, "
              f"Val Loss: {avg_val_loss:.4f}, "
              f"LR: {optimizer.param_groups[0]['lr']:.6f}")

        # Save best model
        if save_path is not None and avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
            }, save_path)
            print(f"Saved best model to {save_path}")
            patience_counter = 0
        else:
            patience_counter += 1
            
        # Early stopping
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered after {patience} epochs without improvement")
            break

    # Plot training curves
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('training_curves.png')
    plt.close()
    print("Training curves saved to training_curves.png")

    return train_losses, val_losses


def test_model(model, test_set, device=None, focal_alpha=None, deep_supervision=False):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    focal_alpha = focal_alpha.to(device)
    model = model.to(device)
    model.eval()
    test_loss = 0.0
    
    criterion = FocalDiceLoss(alpha=focal_alpha, deep_supervision=deep_supervision)

    with torch.no_grad():
        test_bar = tqdm(test_set, desc="Testing")
        for images, masks, _, _ in test_bar:
            images = images.to(device)
            masks = masks.to(device)
            outputs = model(images)

            loss = criterion(outputs, masks)
                
            if not (torch.isnan(loss) or torch.isinf(loss)):
                test_loss += loss.item()
                test_bar.set_postfix(loss=f"{loss.item():.4f}")

    avg_test_loss = test_loss / len(test_set)
    print(f"Test Loss: {avg_test_loss:.4f}")
    return avg_test_loss


if __name__ == "__main__":
    dataset_root = "Dataset"
    batch_size = 16
    image_size = (256, 256)
    num_epochs = 100
    learning_rate = 0.001 
    weight_decay = 5e-5  # Added L2 regularization
    gradient_clip = 1.0  # Gradient clipping threshold
    save_path = "kmunnet.pth"
    supervision=True
    
    try:
        print("=" * 60)
        print("Loading datasets...")
        print("=" * 60)
        
        train_set, val_set, weights = train_loader(
            dataset_root=dataset_root,
            split=0.8,
            batch_size=batch_size,
            image_size=image_size,
            augment=True
        )

        test_set = test_loader(
            dataset_root=dataset_root,
            batch_size=batch_size,
            image_size=image_size
        )
        
        print(f"Training batches: {len(train_set)}")
        print(f"Testing batches: {len(test_set)}")

        print("\n" + "=" * 60)
        print("Initializing model...")
        print("=" * 60)
        
        model = ModifiedKM_UNet(input_channels=1, 
                      num_classes=3,
                      embed_dims=[128, 160, 256], 
                      deep_supervision=supervision)
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")

        print("\n" + "=" * 60)
        print("Starting training with stabilization...")
        print(f"Learning Rate: {learning_rate}")
        print(f"Weight Decay: {weight_decay}")
        print(f"Gradient Clipping: {gradient_clip}")
        print("=" * 60)  
        
        train_loss, val_loss = train_model(model,train_set=train_set, val_set=val_set,num_epochs=num_epochs,
                save_path=save_path, learning_rate=learning_rate, weight_decay=weight_decay, gradient_clip=gradient_clip, focal_alpha=weights,  deep_supervision=supervision)
     
        print("\n" + "=" * 60)
        print("Training completed!")
        print("=" * 60)

        # Load best model and test
        print("\nLoading best model for testing...")
        checkpoint = torch.load(save_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        print("\n" + "=" * 60)
        print("Testing model...")
        print("=" * 60)
       
        test_loss = test_model(model, test_set,focal_alpha=weights, deep_supervision=supervision)

        print("\n" + "=" * 60)
        print("All done!")
        print("=" * 60)

    except Exception as e:
        print(f"\nError occurred: {str(e)}")
        import traceback
        traceback.print_exc()