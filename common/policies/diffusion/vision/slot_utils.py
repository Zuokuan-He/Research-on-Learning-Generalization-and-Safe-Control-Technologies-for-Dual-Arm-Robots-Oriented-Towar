import os
import wandb
import torch.nn.functional as F
import matplotlib.pyplot as plt
import torchvision.utils as vutils
import numpy as np

def train_visualize_slots(cam_i,imgs,masks,recons,_vis_counter,num_samples, use_writer):
    vis_dir = f"plt/SlotVisual/train_step_{_vis_counter}/cam_{cam_i}"
    os.makedirs(vis_dir, exist_ok=True)

    for i in range(min(num_samples, imgs.shape[0])):
        img = imgs[i].cpu().numpy().transpose(1, 2, 0)
        mask = masks[i].detach().cpu().numpy()
        recon = recons[i].sum(0).detach().cpu().numpy().transpose(1, 2, 0)
        draw_slots(img, mask, recon, os.path.join(vis_dir, f"sample_{i}.png"))

    if wandb.run is not None:
        img_grid = []
        for i in range(min(num_samples, imgs.shape[0])):
            img_resized = F.interpolate(imgs[i].unsqueeze(0), size=recons.shape[-2:], mode='bilinear', align_corners=False).squeeze(0)
            vis_tensor = vutils.make_grid([
                img_resized,
                recons[i].sum(0),
                *[recons[i][j] * masks[i][j].unsqueeze(0) for j in range(min(3, masks.shape[1]))]
            ], nrow=1, normalize=False)
            img_grid.append(wandb.Image(vis_tensor, caption=f"Sample {i}"))
        wandb.log({f"SlotVisual/train_step_{_vis_counter}/cam_{cam_i}": img_grid})

    if use_writer is not None:
        log_slots_to_tensorboard(use_writer, _vis_counter, imgs, masks, recons, max_items=num_samples)


def draw_slots(image, masks, recon, save_path):
    """
    Enhanced slot visualization:
    - Input image
    - Reconstructed image (all slots sum)
    - Segmentation map (argmax colored mask)

    Args:
        image: [H, W, 3] original image
        masks: [N_slots, H, W] slot masks (softmaxed)
        recon: [H, W, 3] reconstructed image (summed over slots)
        save_path: str, where to save the visualization
    """
    num_slots, H, W = masks.shape

    # === Convert masks to argmax segmentation ===
    seg_mask = np.argmax(masks, axis=0)  # [H, W]
    cmap = plt.get_cmap('tab20')
    seg_img = cmap(seg_mask / max(num_slots - 1, 1))[:, :, :3]  # [H, W, 3]

    fig, axs = plt.subplots(1, 3, figsize=(12, 4))

    axs[0].imshow(np.clip(image, 0, 1))
    axs[0].set_title("Input")
    axs[0].axis("off")

    axs[1].imshow(np.clip(recon, 0, 1))
    axs[1].set_title("Reconstruction")
    axs[1].axis("off")

    axs[2].imshow(np.clip(seg_img, 0, 1))
    axs[2].set_title("Slot Segmentation")
    axs[2].axis("off")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def log_slots_to_tensorboard(use_writer, step, imgs, masks, recons, max_items=None):
    """
    Logs slot visualizations to TensorBoard at given step.

    Args:
        writer: TensorBoard SummaryWriter
        step: global training step
        imgs: [B, 3, H, W] input images
        masks: [B, N, H, W] slot masks
        recons: [B, N, 3, H, W] slot reconstructions
        max_items: number of samples to log
    """
    B, N, _, H_slot, W_slot = recons.shape
    
    if use_writer is None:
        return

    limit = min(max_items if max_items is not None else B, B)   # ★ 用传入的 max_items
    for i in range(limit):
        # === Resize 原图到 slot 尺寸 ===
        img_resized = F.interpolate(imgs[i].unsqueeze(0), size=(H_slot, W_slot), mode='bilinear', align_corners=False).squeeze(0)

        recon_sum = recons[i].sum(0).clamp(0, 1)  # [3, H, W]
        obj_imgs = [recons[i][j] * masks[i][j].unsqueeze(0) for j in range(min(3, N))]

        grid = vutils.make_grid(
            [img_resized] + [recon_sum] + obj_imgs, nrow=1, normalize=True
        )

        use_writer.add_image(f"slots/sample_{i}", grid, global_step=step)
