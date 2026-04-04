"""
Dataset Style Inversion (DSI) — Style Token Optimisation
=========================================================
Learns a single continuous style token S* in the SD v1.5 text-embedding space
that encodes the appearance distribution of the target domain (RealDriveSim L3
+ Cityscapes), aligning synthetic priors with real-world style.

Optimisation objective:
    S* = argmin_S  E_{x~D_target, t~U[1,T], ε~N(0,I)}
                   ||ε - ε_θ(z_t, t, C_i(y_S))||²₂

Where:
    z_t   = sqrt(ᾱ_t)*E(x) + sqrt(1-ᾱ_t)*ε     (noisy latent)
    ε_θ   = frozen SD v1.5 U-Net
    C_i   = frozen CLIP text encoder
    y_S   = [prefix tokens | S | class_token]     (learnable S only)

Usage:
    # Install: pip install diffusers==0.27.2 transformers==4.40.0 accelerate==0.29.3
    python phase2_generative/scripts/dsi_style_token_optimization.py \
        --config phase2_generative/configs/dsi_config.yaml \
        [--resume phase2_generative/outputs/dsi_token/S_1500.pt]
"""

import argparse
import json
import math
import pathlib
import random
import sys
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# Deferred imports (require pip install diffusers transformers)
def _require_diffusers():
    try:
        import diffusers
        import transformers
        return diffusers, transformers
    except ImportError:
        print("ERROR: diffusers and transformers not installed.")
        print("  pip install diffusers==0.27.2 transformers==4.40.0 accelerate==0.29.3")
        sys.exit(1)

WORKSPACE = pathlib.Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class TargetDomainDataset(torch.utils.data.Dataset):
    """
    Loads target-domain images from RealDriveSim (adverse_weather_batch_1)
    and Cityscapes val.  Returns PIL images (to be VAE-encoded on GPU).
    """
    def __init__(self, sources, image_size=512, augment=True, seed=42):
        from PIL import Image
        import torchvision.transforms as T

        self.image_size = image_size
        self.paths: list[pathlib.Path] = []

        for src in sources:
            root = WORKSPACE / src["root"]
            if not root.exists():
                print(f"[WARN] Target domain root not found: {root}")
                continue
            pngs = list(root.rglob("*.png")) + list(root.rglob("*.jpg"))
            rng  = random.Random(seed)
            rng.shuffle(pngs)
            n    = min(src["n_images"], len(pngs))
            self.paths.extend(pngs[:n])
            print(f"  {src['split']:40s}: {n:,} images loaded")

        if augment:
            self.transform = T.Compose([
                T.Resize((image_size, image_size)),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
                T.ToTensor(),
                T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ])
        else:
            self.transform = T.Compose([
                T.Resize((image_size, image_size)),
                T.ToTensor(),
                T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ])

        print(f"  Total target-domain images: {len(self.paths):,}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        from PIL import Image
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img)


# ---------------------------------------------------------------------------
# DSI Optimiser
# ---------------------------------------------------------------------------
class DSIOptimiser:
    """
    Wraps the SD v1.5 pipeline components needed for DSI optimisation.
    Only the style token embedding S is trainable; everything else is frozen.
    """

    def __init__(self, cfg: dict, device: torch.device):
        diffusers, transformers = _require_diffusers()
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        model_id = cfg["model"]["base"]
        dtype     = torch.float16 if cfg["model"]["dtype"] == "float16" else torch.float32
        self.dtype  = dtype
        self.device = device

        print(f"Loading SD v1.5 components from {model_id} ...")

        # VAE (encoder only needed for DSI)
        self.vae = AutoencoderKL.from_pretrained(
            model_id, subfolder="vae", torch_dtype=dtype
        ).to(device).eval()

        # U-Net (frozen)
        self.unet = UNet2DConditionModel.from_pretrained(
            model_id, subfolder="unet", torch_dtype=dtype
        ).to(device).eval()

        # Text encoder + tokenizer
        self.tokenizer    = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(
            model_id, subfolder="text_encoder", torch_dtype=dtype
        ).to(device).eval()

        # Noise scheduler (DDPM — used to sample t and compute ᾱ_t)
        self.scheduler = DDPMScheduler.from_pretrained(model_id, subfolder="scheduler")

        # Freeze all model parameters
        for param in [*self.vae.parameters(),
                      *self.unet.parameters(),
                      *self.text_encoder.parameters()]:
            param.requires_grad_(False)

        # ---- Register learnable style token ----------------------------------
        placeholder = cfg["token"]["placeholder"]   # e.g. "<rds-style>"
        init_word   = cfg["token"]["init_word"]      # e.g. "photograph"

        # Add placeholder to tokenizer vocabulary
        self.tokenizer.add_tokens([placeholder])
        self.text_encoder.resize_token_embeddings(len(self.tokenizer))

        # Initialise placeholder embedding from init_word
        init_ids  = self.tokenizer(init_word, return_tensors="pt").input_ids
        init_ids  = init_ids[:, 1:-1]  # strip BOS/EOS
        with torch.no_grad():
            init_emb = self.text_encoder.get_input_embeddings()(
                init_ids.to(device)
            ).mean(dim=1)  # [1, 768]

        placeholder_id = self.tokenizer.convert_tokens_to_ids(placeholder)
        self.placeholder_id = placeholder_id

        # The style token is the ONLY trainable parameter
        embed_layer = self.text_encoder.get_input_embeddings()
        with torch.no_grad():
            embed_layer.weight[placeholder_id] = init_emb.squeeze(0).float()

        # Make only the placeholder embedding row trainable
        self.token_param = embed_layer.weight[placeholder_id:placeholder_id+1]
        self.token_param = torch.nn.Parameter(
            embed_layer.weight[placeholder_id:placeholder_id+1].detach().clone().float()
        )
        # Hook: keep the embed_layer.weight synced to token_param each forward
        self._embed_layer = embed_layer
        self.placeholder_id = placeholder_id

        print(f"  Style token '{placeholder}' registered (id={placeholder_id})")
        print(f"  Initialised from '{init_word}' embedding (dim={self.token_param.shape[-1]})")

    def _sync_embedding(self):
        """Write token_param back into the frozen embedding table before forward."""
        with torch.no_grad():
            self._embed_layer.weight[self.placeholder_id] = (
                self.token_param.data.to(self.dtype)
            )

    def compute_loss(self, pixel_values: torch.Tensor, prompt: str) -> torch.Tensor:
        """
        Core DSI loss: ||ε - ε_θ(z_t, t, C_i(y_S))||²₂

        Args:
            pixel_values : [B, 3, H, W] normalised to [-1, 1]  (target images)
            prompt       : text prompt containing placeholder token
        Returns:
            scalar loss tensor (float32, with grad through token_param)
        """
        self._sync_embedding()
        B = pixel_values.shape[0]

        # --- Encode images to latent space (VAE) ---
        with torch.no_grad():
            latents = self.vae.encode(
                pixel_values.to(self.device, self.dtype)
            ).latent_dist.sample()
            latents = latents * self.vae.config.scaling_factor  # [B, 4, h, w]

        # --- Sample noise and timesteps ---
        noise = torch.randn_like(latents)
        t     = torch.randint(
            1, self.scheduler.config.num_train_timesteps,
            (B,), device=self.device, dtype=torch.long
        )
        z_t   = self.scheduler.add_noise(latents, noise, t)  # [B, 4, h, w]

        # --- Text conditioning C_i(y_S) ---
        tok = self.tokenizer(
            [prompt] * B,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)

        # text_encoder forward — gradient flows through placeholder embedding
        encoder_hidden = self.text_encoder(**tok).last_hidden_state  # [B, L, 768]
        encoder_hidden = encoder_hidden.to(self.dtype)

        # --- U-Net noise prediction (frozen) ---
        with torch.cuda.amp.autocast(enabled=(self.dtype == torch.float16)):
            noise_pred = self.unet(z_t, t, encoder_hidden_states=encoder_hidden).sample

        # --- DSI loss ---
        loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")
        return loss


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------
def run_dsi(cfg: dict, resume: pathlib.Path | None = None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    torch.manual_seed(cfg["optimisation"]["seed"])
    np.random.seed(cfg["optimisation"]["seed"])

    out_dir = WORKSPACE / cfg["checkpointing"]["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build dataset
    dataset = TargetDomainDataset(
        sources    = cfg["target_domain"]["sources"],
        image_size = cfg["target_domain"]["image_size"],
        augment    = cfg["target_domain"]["augment"],
        seed       = cfg["optimisation"]["seed"],
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size  = cfg["optimisation"]["batch_size"],
        shuffle     = True,
        num_workers = 2,
        pin_memory  = True,
        drop_last   = True,
    )

    # Build model
    dsi = DSIOptimiser(cfg, device)

    # Prompt: simple class-agnostic style prompt
    placeholder = cfg["token"]["placeholder"]
    prompt      = f"{placeholder} urban driving scene, photorealistic"

    # Optimiser (only token_param)
    total_steps = cfg["optimisation"]["steps"]
    optimizer   = AdamW(
        [dsi.token_param],
        lr           = cfg["optimisation"]["lr"],
        weight_decay = 0.0,
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max  = total_steps,
        eta_min = cfg["optimisation"]["lr_min"],
    )

    # Resume
    start_step = 0
    if resume is not None and resume.exists():
        ckpt       = torch.load(resume, map_location="cpu")
        dsi.token_param.data.copy_(ckpt["token"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_step = ckpt["step"]
        print(f"Resumed from {resume.name} (step {start_step})")

    # Training loop
    loss_window = deque(maxlen=cfg["logging"]["loss_window"])
    data_iter   = iter(loader)
    step        = start_step
    log_every   = cfg["logging"]["log_every"]
    ckpt_every  = cfg["checkpointing"]["interval"]
    log_path    = out_dir / "dsi_training_log.jsonl"

    print(f"\nStarting DSI optimisation: {total_steps} steps")
    print(f"  Prompt: \"{prompt}\"")
    print(f"  Output: {out_dir}\n")

    optimizer.zero_grad()

    while step < total_steps:
        # Cycle through dataloader
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch     = next(data_iter)

        loss = dsi.compute_loss(batch, prompt)
        loss.backward()

        # Gradient clip
        torch.nn.utils.clip_grad_norm_(
            [dsi.token_param], cfg["optimisation"]["gradient_clip"]
        )
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        step         += 1
        loss_val      = loss.item()
        loss_window.append(loss_val)

        # Logging
        if step % log_every == 0 or step == total_steps:
            avg_loss = sum(loss_window) / len(loss_window)
            lr_now   = scheduler.get_last_lr()[0]
            print(f"  step={step:5d}/{total_steps}  loss={loss_val:.4f}  "
                  f"avg={avg_loss:.4f}  lr={lr_now:.2e}")
            with open(log_path, "a") as f:
                f.write(json.dumps({
                    "step": step, "loss": loss_val,
                    "loss_avg": avg_loss, "lr": lr_now,
                }) + "\n")

        # Checkpoint
        if step % ckpt_every == 0 or step == total_steps:
            ckpt_name = f"S_{step}.pt" if step < total_steps else "S_star.pt"
            ckpt_path = out_dir / ckpt_name
            torch.save({
                "step":      step,
                "token":     dsi.token_param.data.cpu(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "config":    cfg,
                "prompt":    prompt,
            }, ckpt_path)
            print(f"  [CKPT] Saved {ckpt_name}")

    print(f"\nDSI optimisation complete.")
    print(f"  S* saved to: {out_dir / 'S_star.pt'}")
    print(f"  Training log: {log_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="DSI Style Token Optimisation")
    parser.add_argument("--config", type=pathlib.Path,
                        default=WORKSPACE / "phase2_generative/configs/dsi_config.yaml")
    parser.add_argument("--resume", type=pathlib.Path, default=None,
                        help="Path to a checkpoint .pt to resume from")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    run_dsi(cfg, resume=args.resume)


if __name__ == "__main__":
    main()
