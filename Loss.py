import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalDiceLoss(nn.Module):
    def __init__(self, gamma=4.0, alpha=None, smooth=1e-5, deep_supervision=False,
                 lambda_skel=2.0, lambda_dist=1.0, num_fg_classes=2):
        super().__init__()
        self.gamma = gamma
        self.smooth = smooth
        self.deep_supervision = deep_supervision
        self.lambda_skel = lambda_skel
        self.lambda_dist = lambda_dist     
        self.num_fg_classes = num_fg_classes 

        # Register as buffer so it moves to the correct device with .to(device)
        total = alpha.sum()
        alpha = total / ((num_fg_classes + 1) * alpha)
        alpha = torch.clamp(alpha / alpha.sum(), min=0.05)

        if alpha is not None:
            self.register_buffer('alpha', alpha)
        else:
            self.register_buffer('alpha', None)
            
        _total = alpha.sum()
        self.register_buffer('skel_pos_weight', torch.tensor([
            _total / (2 * alpha[1]),   # catheter
            _total / (2 *  alpha[2]),   # guidewire
        ]))
        

    def focal_loss(self, input, target):
        # Standard cross-entropy per pixel
        ce_loss = F.cross_entropy(input, target, weight=self.alpha, reduction='none')
        # pt is the probability assigned to the correct class
        pt = torch.exp(-ce_loss)
        focal = ((1 - pt) ** self.gamma) * ce_loss
        return focal.mean()

    def dice_loss(self, input, target, num_classes=3):
        probs = F.softmax(input, dim=1)
        
        # Weight rarer classes more heavily in Dice
        class_weights = [0.2, 6.0, 16.0]  # bg, catheter, guidewire
        
        dice_loss = 0.0
        total_weight = 0.0
        cls_indices = torch.arange(1, num_classes, device=probs.device)
        pred_flat = probs[:, 1:].flatten(2)
        target_flat = (target.flatten(1).unsqueeze(1) == cls_indices.view(1, -1, 1)).float()

        intersection = (pred_flat * target_flat).sum(2)
        union = pred_flat.sum(2) + target_flat.sum(2)
        dice = (2. * intersection + self.smooth) / (union + self.smooth)

        weights = torch.tensor(class_weights[1:], dtype=torch.float32, device=probs.device).view(1, -1)
        dice_loss = (weights * (1 - dice.mean(0))).sum()
        total_weight = sum(class_weights[1:])

        return dice_loss / total_weight
    
    
    def skel_loss(self, skel_logits, skel_gt):
        # Resize GT down to bottleneck resolution if needed
        if skel_logits.shape[-2:] != skel_gt.shape[-2:]:
            skel_gt = F.interpolate(skel_gt, size=skel_logits.shape[-2:], mode='nearest')
 
        loss = 0.
        for i in range(self.num_fg_classes):
            loss += F.binary_cross_entropy_with_logits(
                skel_logits[:, i],
                skel_gt[:, i],
                pos_weight=self.skel_pos_weight[i].to(skel_logits.device),
            )
        return loss / self.num_fg_classes
    
 
    # distance transform SmoothL1
    def dist_loss(self, dist_logits, dist_gt):
        if dist_logits.shape[-2:] != dist_gt.shape[-2:]:
            dist_gt = F.interpolate(dist_gt, size=dist_logits.shape[-2:],
                                    mode='bilinear', align_corners=False)
        return F.smooth_l1_loss(dist_logits, dist_gt)
    

    def forward(self, input, target, skel_logits=None, skel_gt=None,
                dist_logits=None, dist_gt=None):
        seg = input['seg'] if isinstance(input, dict) else input
 
        if not self.deep_supervision:
            seg_loss = self.focal_loss(seg, target) + self.dice_loss(seg, target)
        else:
            main = seg[0]
            seg_loss = self.focal_loss(main, target) + self.dice_loss(main, target)
            aux_weights = [0.4, 0.3, 0.2, 0.1]
            for i, aux in enumerate(seg[1:]):
                w = aux_weights[i]
                seg_loss += w * (self.focal_loss(aux, target) + self.dice_loss(aux, target))
 
        # auxiliary topology losses (only when GT is provided) 
        topo_loss = 0.
        if skel_logits is not None and skel_gt is not None:
            topo_loss += self.lambda_skel * self.skel_loss(skel_logits, skel_gt)
        if dist_logits is not None and dist_gt is not None:
            topo_loss += self.lambda_dist * self.dist_loss(dist_logits, dist_gt)
 
        return seg_loss + topo_loss