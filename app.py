"""Interactive Gradio live demo for Image Deblurring & Denoising.

Features:
- Automatic CPU / CUDA selection and `map_location="cpu"` safe checkpoint loading
- Supports both `Residual U-Net` (`checkpoints/best_unet.pth`) and
  `Baseline Autoencoder` (`checkpoints/best_ae.pth`)
- Explicit auto-pad (to multiple of 8) & crop back to original dimensions so
  arbitrary-resolution photos never fail at MaxPool / Skip Concatenation layers
- Interactive Before / After comparison slider (`gr.ImageSlider`)
- Presentation helper: "Görsele Sentetik Bulanıklık Ekle" mode to degrade any
  clean photo on the spot, restore it, and automatically display PSNR/SSIM gains
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.degradation import (
    DegradationPipeline,
    apply_gaussian_blur,
    apply_gaussian_noise,
    apply_motion_blur,
)
from metrics import calculate_psnr, calculate_ssim
from models import build_model

CHECKPOINT_PATHS: Dict[str, Path] = {
    "Residual U-Net": Path("checkpoints/best_unet.pth"),
    "Baseline Autoencoder": Path("checkpoints/best_ae.pth"),
}

MODEL_KEYS: Dict[str, str] = {
    "Residual U-Net": "unet",
    "Baseline Autoencoder": "ae",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_MODEL_CACHE: Dict[str, Tuple[nn.Module, bool, float]] = {}


def ensure_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """Converts grayscale, RGBA, or float numpy arrays into clean (H, W, 3) uint8 RGB."""
    if image.ndim == 2:
        image = np.stack([image, image, image], axis=-1)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = image[:, :, :3]
    elif image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Desteklenmeyen görsel boyutu: {image.shape}")

    if image.dtype != np.uint8:
        if image.max() <= 1.0:
            image = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
        else:
            image = np.clip(np.round(image), 0, 255).astype(np.uint8)
    return image


def uint8_to_tensor(rgb_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    """Converts (H, W, 3) uint8 RGB array to (1, 3, H, W) float32 [0, 1] tensor."""
    arr = np.ascontiguousarray(rgb_uint8.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).to(device)


def tensor_to_uint8(tensor: torch.Tensor) -> np.ndarray:
    """Converts (1, 3, H, W) float32 [0, 1] tensor back to (H, W, 3) uint8 RGB array."""
    arr = tensor.squeeze(0).detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)


def get_or_load_model(model_label: str) -> Tuple[nn.Module, bool]:
    """Loads checkpoint with `map_location='cpu'` compatibility and caches by file mtime."""
    ckpt_path = CHECKPOINT_PATHS[model_label]
    arch_key = MODEL_KEYS[model_label]
    mtime = ckpt_path.stat().st_mtime if ckpt_path.exists() else -1.0

    cached = _MODEL_CACHE.get(model_label)
    if cached is not None and cached[2] == mtime:
        return cached[0], cached[1]

    model = build_model(arch_key)
    is_trained = False

    if ckpt_path.exists():
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        except Exception:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        is_trained = not (isinstance(ckpt, dict) and ckpt.get("smoke_test", False))

    model = model.to(DEVICE)
    model.eval()
    _MODEL_CACHE[model_label] = (model, is_trained, mtime)
    return model, is_trained


@torch.no_grad()
def auto_pad_and_restore(
    model: nn.Module,
    input_tensor: torch.Tensor,
    multiple: int = 8,
) -> Tuple[torch.Tensor, float]:
    """Pads spatial dimensions to a multiple of 8, runs inference, and crops back.

    Prevents dimension mismatch errors in 3-level MaxPool / Upsample U-Net blocks
    for arbitrary full-resolution user photos.
    """
    _, _, orig_h, orig_w = input_tensor.shape
    pad_h = (multiple - orig_h % multiple) % multiple
    pad_w = (multiple - orig_w % multiple) % multiple

    if pad_h > 0 or pad_w > 0:
        pad_mode = "reflect" if (orig_h > pad_h and orig_w > pad_w) else "replicate"
        padded = F.pad(input_tensor, (0, pad_w, 0, pad_h), mode=pad_mode)
    else:
        padded = input_tensor

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    restored_padded = model(padded)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    restored = torch.clamp(restored_padded[:, :, :orig_h, :orig_w], 0.0, 1.0)
    return restored, elapsed_ms


def synthesize_presentation_blur(
    clean_uint8: np.ndarray,
    blur_mode: str,
    kernel_size: int,
    motion_angle: float,
    noise_sigma: float,
) -> np.ndarray:
    """Applies on-demand synthetic blur + mild noise for live presentation demos."""
    work = clean_uint8.astype(np.float32) / 255.0
    k_odd = int(kernel_size) if int(kernel_size) % 2 == 1 else int(kernel_size) + 1

    if blur_mode == "Hareket Bulanıklığı (Motion Blur)":
        work = apply_motion_blur(work, kernel_size=k_odd, angle=float(motion_angle))
        if noise_sigma > 0.0:
            work = apply_gaussian_noise(work, sigma=float(noise_sigma))
    elif blur_mode == "Gaussian Bulanıklık (Defocus)":
        sigma = max(0.6, k_odd / 4.5)
        work = apply_gaussian_blur(work, kernel_size=k_odd, sigma=sigma)
        if noise_sigma > 0.0:
            work = apply_gaussian_noise(work, sigma=float(noise_sigma))
    else:
        pipeline = DegradationPipeline()
        return pipeline(clean_uint8)

    return np.clip(np.round(work * 255.0), 0, 255).astype(np.uint8)


def get_checkpoint_status_markdown() -> str:
    """Builds a concise status banner showing available model checkpoints."""
    items = []
    for label, path in CHECKPOINT_PATHS.items():
        if path.exists():
            items.append(f"**{label}:** `{path.as_posix()}` (Hazır)")
        else:
            items.append(f"**{label}:** `{path.as_posix()}` *(Bulunamadı — eğitimsiz ağırlıklarla demo modu)*")
    return f"**Çalışma Cihazı:** `{DEVICE.type.upper()}` &nbsp;|&nbsp; " + " &nbsp;|&nbsp; ".join(items)


def process_image(
    input_image: Optional[np.ndarray],
    reference_image: Optional[np.ndarray],
    model_choice: str,
    enable_synthetic_blur: bool,
    blur_mode: str,
    kernel_size: int,
    motion_angle: float,
    noise_sigma: float,
):
    """Main Gradio callback performing optional synthetic degradation, restoration, and IQA."""
    if input_image is None:
        raise ValueError("Lütfen önce bir girdi görseli yükleyin.")

    raw_rgb = ensure_rgb_uint8(input_image)
    ref_rgb: Optional[np.ndarray] = ensure_rgb_uint8(reference_image) if reference_image is not None else None

    if enable_synthetic_blur:
        # In presentation mode, the uploaded clean photo automatically acts as HR reference if none supplied
        if ref_rgb is None:
            ref_rgb = raw_rgb.copy()
        degraded_rgb = synthesize_presentation_blur(
            clean_uint8=raw_rgb,
            blur_mode=blur_mode,
            kernel_size=kernel_size,
            motion_angle=motion_angle,
            noise_sigma=noise_sigma,
        )
    else:
        degraded_rgb = raw_rgb

    model, is_trained = get_or_load_model(model_choice)
    inp_tensor = uint8_to_tensor(degraded_rgb, device=DEVICE)
    out_tensor, inference_ms = auto_pad_and_restore(model=model, input_tensor=inp_tensor, multiple=8)
    restored_rgb = tensor_to_uint8(out_tensor)

    h, w, _ = restored_rgb.shape
    ckpt_note = "" if is_trained else " *(Uyarı: Eğitilmiş checkpoint bulunamadı / smoke-test ağırlığı yüklü)*"

    lines = [
        f"### Sonuç Özeti — {model_choice}{ckpt_note}",
        f"- **Çözünürlük:** `{w} x {h}` piksel (Auto-Pad & Crop: 8'in katı uyumlu)",
        f"- **Çıkarım Süresi:** `{inference_ms:.2f} ms` (`{DEVICE.type.upper()}`)",
    ]

    if ref_rgb is not None:
        if ref_rgb.shape != restored_rgb.shape:
            lines.append(
                f"- **PSNR / SSIM:** *Referans görsel boyutu (`{ref_rgb.shape[1]}x{ref_rgb.shape[0]}`) "
                f"girdi boyutuyla (`{w}x{h}`) eşleşmediği için hesaplanamadı.*"
            )
        else:
            ref_tensor = uint8_to_tensor(ref_rgb, device=DEVICE)
            in_psnr = calculate_psnr(inp_tensor, ref_tensor)
            in_ssim = calculate_ssim(inp_tensor, ref_tensor)
            out_psnr = calculate_psnr(out_tensor, ref_tensor)
            out_ssim = calculate_ssim(out_tensor, ref_tensor)
            delta_psnr = out_psnr - in_psnr
            delta_ssim = out_ssim - in_ssim
            sign_p = "+" if delta_psnr >= 0 else ""
            sign_s = "+" if delta_ssim >= 0 else ""

            lines.extend(
                [
                    f"- **Bozuk Girdi (Öncesi):** PSNR = `{in_psnr:.2f} dB` | SSIM = `{in_ssim:.4f}`",
                    f"- **Netleştirilmiş (Sonrası):** PSNR = **`{out_psnr:.2f} dB`** (`{sign_p}{delta_psnr:.2f} dB`) "
                    f"| SSIM = **`{out_ssim:.4f}`** (`{sign_s}{delta_ssim:.4f}`)",
                ]
            )
    else:
        lines.append(
            "- **PSNR / SSIM:** *Anlık metrik hesabı için opsiyonel Referans (HR) görsel yükleyin "
            "veya 'Görsele Sentetik Bulanıklık Ekle' modunu etkinleştirin.*"
        )

    metrics_md = "\n".join(lines)
    return (degraded_rgb, restored_rgb), restored_rgb, metrics_md, get_checkpoint_status_markdown()


def build_demo():
    """Constructs and returns the Gradio Blocks application."""
    import gradio as gr

    with gr.Blocks(title="Residual U-Net — Görüntü Netleştirme (Deblurring & Denoising)") as demo:
        gr.Markdown(
            "# Görüntü Netleştirme (Image Deblurring & Denoising)\n"
            "**Residual U-Net** ve **Baseline Convolutional Autoencoder** mimarileriyle bulanık ve hafif gürültülü "
            "görüntülerin restorasyonu."
        )
        status_banner = gr.Markdown(value=get_checkpoint_status_markdown())

        with gr.Row():
            with gr.Column(scale=5):
                input_img = gr.Image(
                    type="numpy",
                    label="Girdi Görseli (Sürükle & Bırak)",
                )
                model_selector = gr.Radio(
                    choices=["Residual U-Net", "Baseline Autoencoder"],
                    value="Residual U-Net",
                    label="Model Seçimi",
                )

                synthetic_toggle = gr.Checkbox(
                    value=False,
                    label="Görsele Sentetik Bulanıklık Ekle (Sunum / Test Modu — Temiz fotoğrafı bozup netleştirir)",
                )

                with gr.Accordion("Sentetik Bulanıklık & Gürültü Ayarları", open=False):
                    blur_mode = gr.Dropdown(
                        choices=[
                            "Hareket Bulanıklığı (Motion Blur)",
                            "Gaussian Bulanıklık (Defocus)",
                            "Karışık (Rastgele Pipeline)",
                        ],
                        value="Hareket Bulanıklığı (Motion Blur)",
                        label="Bozulma Türü",
                    )
                    kernel_slider = gr.Slider(
                        minimum=5,
                        maximum=19,
                        step=2,
                        value=11,
                        label="Bulanıklık Çekirdek Boyutu (Kernel Size)",
                    )
                    angle_slider = gr.Slider(
                        minimum=0,
                        maximum=175,
                        step=5,
                        value=30,
                        label="Hareket Bulanıklığı Açısı (Derece)",
                    )
                    noise_slider = gr.Slider(
                        minimum=0.0,
                        maximum=0.04,
                        step=0.005,
                        value=0.015,
                        label="Gaussian Gürültü Seviyesi (Sigma)",
                    )

                with gr.Accordion("Opsiyonel: Referans Temiz (HR) Görsel (PSNR / SSIM İçin)", open=False):
                    ref_img = gr.Image(
                        type="numpy",
                        label="Referans Temiz Görsel (Ground Truth HR)",
                    )

                run_btn = gr.Button("Görseli Netleştir", variant="primary")

            with gr.Column(scale=7):
                slider_out = gr.ImageSlider(
                    type="numpy",
                    label="Öncesi (Bulanık Girdi) ↔ Sonrası (Netleştirilmiş Çıktı)",
                )
                metrics_box = gr.Markdown(
                    value="*Görsel yükleyip **Görseli Netleştir** butonuna tıklayın.*"
                )
                with gr.Accordion("Tam Çözünürlüklü Netleştirilmiş Çıktı (İndirilebilir)", open=False):
                    restored_out = gr.Image(type="numpy", label="Netleştirilmiş Görsel")

        run_btn.click(
            fn=process_image,
            inputs=[
                input_img,
                ref_img,
                model_selector,
                synthetic_toggle,
                blur_mode,
                kernel_slider,
                angle_slider,
                noise_slider,
            ],
            outputs=[slider_out, restored_out, metrics_box, status_banner],
        )

    return demo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch Gradio Live Demo for Image Deblurring & Denoising.")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Server bind address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=7860, help="Server port (default: 7860).")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link.")
    return parser.parse_args()


if __name__ == "__main__":
    cli_args = parse_args()
    app = build_demo()
    app.launch(server_name=cli_args.host, server_port=cli_args.port, share=cli_args.share)
