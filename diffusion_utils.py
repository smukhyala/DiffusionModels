"""
diffusion_utils.py - Utility functions for DeepFloyd IF diffusion model experiments.

Provides helpers for image conversion, display, I/O, classical denoising,
and frequency-domain filtering used in visual anagrams and hybrid images.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as TF


def tensor_to_image(tensor):
    """Convert a [-1, 1] image tensor to a [0, 1] numpy array for matplotlib.

    Args:
        tensor: torch.Tensor of shape (1, 3, H, W) or (3, H, W), range [-1, 1].

    Returns:
        numpy array of shape (H, W, 3) in [0, 1], suitable for plt.imshow().
    """
    if isinstance(tensor, np.ndarray):
        return tensor

    img = tensor.cpu().detach().float()
    if img.ndim == 4:
        img = img.squeeze(0)  # (1, 3, H, W) -> (3, H, W)
    img = img.clamp(-1, 1)
    img = (img + 1) / 2  # [-1, 1] -> [0, 1]
    img = img.permute(1, 2, 0).numpy()  # (3, H, W) -> (H, W, 3)
    return img


def show_images(images, titles=None, figsize=(15, 5), save_path=None):
    """Display a row of images with optional titles.

    Args:
        images: List of tensors or numpy arrays.
        titles: Optional list of title strings.
        figsize: Figure size tuple.
        save_path: If provided, save the figure to this path.
    """
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]

    for i, img in enumerate(images):
        if isinstance(img, torch.Tensor):
            img = tensor_to_image(img)
        axes[i].imshow(img)
        if titles and i < len(titles):
            axes[i].set_title(titles[i])
        axes[i].axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
    plt.show()


def save_image(tensor, path):
    """Save an image tensor as a PNG file.

    Args:
        tensor: torch.Tensor of shape (1, 3, H, W) or (3, H, W), range [-1, 1].
        path: Output file path.
    """
    img_np = tensor_to_image(tensor)
    img_uint8 = (img_np * 255).clip(0, 255).astype(np.uint8)
    Image.fromarray(img_uint8).save(path)


def load_test_image(size=64):
    """Load a test image from torchvision, resized and normalized to [-1, 1].

    Downloads a sample from the Describable Textures Dataset (small download).
    Falls back to a random colored image if the download fails.

    Args:
        size: Target image size (square).

    Returns:
        torch.Tensor of shape (1, 3, size, size) in range [-1, 1].
    """
    transform = transforms.Compose([
        transforms.Resize(size),
        transforms.CenterCrop(size),
        transforms.ToTensor(),  # [0, 1]
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # [-1, 1]
    ])

    try:
        from torchvision.datasets import CIFAR10
        dataset = CIFAR10(root="/tmp/cifar10", train=True, download=True, transform=transform)
        # Pick a visually interesting image (a horse at index 7000)
        img, _ = dataset[7000]
        return img.unsqueeze(0)  # (1, 3, size, size)
    except Exception:
        # Fallback: generate a simple gradient test image
        x = torch.linspace(-1, 1, size).unsqueeze(0).repeat(size, 1)
        y = torch.linspace(-1, 1, size).unsqueeze(1).repeat(1, size)
        r = x
        g = y
        b = (x + y) / 2
        img = torch.stack([r, g, b], dim=0).unsqueeze(0)
        return img


def classical_denoise(noisy_image, kernel_size=5, sigma=2.0):
    """Apply Gaussian blur as a classical (non-learned) denoising baseline.

    Args:
        noisy_image: torch.Tensor of shape (1, 3, H, W) in [-1, 1].
        kernel_size: Gaussian kernel size (must be odd).
        sigma: Gaussian blur sigma.

    Returns:
        Blurred tensor, same shape and range as input.
    """
    # Ensure kernel_size is odd
    if kernel_size % 2 == 0:
        kernel_size += 1

    blurred = TF.gaussian_blur(
        noisy_image,
        kernel_size=[kernel_size, kernel_size],
        sigma=[sigma, sigma],
    )
    return blurred


def low_pass_filter(tensor, kernel_size=33, sigma=2.0):
    """Apply Gaussian blur as a low-pass filter.

    Used in hybrid image generation to extract low-frequency content.

    Args:
        tensor: torch.Tensor of shape (1, C, H, W).
        kernel_size: Gaussian kernel size (must be odd).
        sigma: Gaussian blur sigma.

    Returns:
        Low-frequency (blurred) tensor, same shape as input.
    """
    if kernel_size % 2 == 0:
        kernel_size += 1

    return TF.gaussian_blur(
        tensor,
        kernel_size=[kernel_size, kernel_size],
        sigma=[sigma, sigma],
    )


def high_pass_filter(tensor, kernel_size=33, sigma=2.0):
    """Extract high-frequency content by subtracting the low-pass result.

    Used in hybrid image generation to extract edges and fine details.

    Args:
        tensor: torch.Tensor of shape (1, C, H, W).
        kernel_size: Gaussian kernel size (must be odd).
        sigma: Gaussian blur sigma.

    Returns:
        High-frequency (detail) tensor, same shape as input.
    """
    return tensor - low_pass_filter(tensor, kernel_size, sigma)
