"""
Level 4 Generative Cohort — SD v1.5 + DSI Style Token + WordNet Hypernyms
==========================================================================
Generates 7,539 photorealistic urban driving images (2,513 per class)
using Stable Diffusion v1.5 conditioned on the optimised DSI style token S*
and WordNet-augmented class prompts.

Prompt template (per image):
    "<rds-style> {class_name}, {hypernym}, {wordnet_def}, inside a {places_scene},
     photorealistic, high detail, urban driving scene"

Guidance scale: 2.0 (low CFG for maximum diversity, prevents mode collapse)
Background: sampled uniformly from Places365 urban category list

Usage:
    # Requires: pip install diffusers transformers nltk accelerate
    #           python -c "import nltk; nltk.download('wordnet')"
    python phase2_generative/scripts/l4_generate_cohort.py \
        --config phase2_generative/configs/l4_generation.yaml \
        --s_star phase2_generative/outputs/dsi_token/S_star.pt

Annotation (Grounding DINO) runs automatically post-generation.
"""

import argparse
import json
import pathlib
import random
import sys
import time
from datetime import datetime

import numpy as np
import torch
import yaml

WORKSPACE = pathlib.Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# WordNet Prompt Builder
# ---------------------------------------------------------------------------
class WordNetPromptBuilder:
    """
    Builds per-class prompts augmented with WordNet hypernyms (h_c) and
    definitions (d_c) to resolve polysemy and semantic errors.

    Falls back to config-specified hypernyms if NLTK not available.
    """

    def __init__(self, cfg: dict):
        self.classes     = cfg["volume"]["classes"]
        self.template    = cfg["prompt_template"]
        self.placeholder = cfg["style_token"]["placeholder"]
        self._wn         = self._load_wordnet()

    def _load_wordnet(self):
        try:
            from nltk.corpus import wordnet as wn
            # Quick check
            _ = wn.synsets("car")
            print("  WordNet: loaded via NLTK")
            return wn
        except Exception:
            print("  WordNet: NLTK unavailable — using config-specified hypernyms")
            return None

    def _wordnet_lookup(self, class_name: str) -> tuple[str, str]:
        """
        Returns (hypernym_string, definition_string) from WordNet for class_name.
        Uses config fallback if NLTK unavailable.
        """
        cfg_cls   = self.classes[class_name]
        cfg_hyp   = cfg_cls["wordnet_hypernym"]
        cfg_def   = cfg_cls["wordnet_def"]

        if self._wn is None:
            return cfg_hyp, cfg_def

        # Map BTL class name to WordNet lemma
        wn_queries = {
            "car":        "car.n.01",
            "pedestrian": "pedestrian.n.01",
            "truck":      "truck.n.01",
        }
        synset_name = wn_queries.get(class_name)
        if synset_name is None:
            return cfg_hyp, cfg_def

        try:
            synset    = self._wn.synset(synset_name)
            # Collect hypernyms up 2 levels
            hypernyms = synset.hypernyms() + sum(
                [h.hypernyms() for h in synset.hypernyms()], []
            )
            hyp_names = [l.name().replace("_", " ")
                         for h in hypernyms for l in h.lemmas()][:5]
            h_c = ", ".join(hyp_names) if hyp_names else cfg_hyp
            d_c = synset.definition()
            return h_c, d_c
        except Exception:
            return cfg_hyp, cfg_def

    def build_prompt(self, class_name: str, places_scene: str) -> str:
        h_c, d_c = self._wordnet_lookup(class_name)
        prompt = self.template.format(
            class_name   = class_name,
            hypernym     = h_c,
            wordnet_def  = d_c,
            places_scene = places_scene,
        )
        return prompt

    def show_prompts(self):
        """Print resolved prompts for all classes (diagnostic)."""
        scenes = ["street", "parking_lot", "crosswalk"]
        print("\n=== Resolved Prompts (sample) ===")
        for cls in self.classes:
            for scene in scenes[:1]:
                p = self.build_prompt(cls, scene)
                print(f"  [{cls}] {p[:140]}...")
        print()


# ---------------------------------------------------------------------------
# Places365 Scene Sampler
# ---------------------------------------------------------------------------
class PlacesSampler:
    def __init__(self, categories_file: pathlib.Path, seed: int = 42):
        if categories_file.exists():
            self.categories = [l.strip() for l in categories_file.read_text().splitlines()
                               if l.strip() and not l.startswith("#")]
        else:
            # Hardcoded fallback
            self.categories = [
                "street", "road", "highway", "parking_lot", "crosswalk",
                "bridge", "tunnel_outdoor", "downtown", "alley",
                "intersection", "roundabout", "residential_neighborhood",
            ]
            print(f"  [WARN] Places file not found: {categories_file} — using fallback")
        self.rng = random.Random(seed)
        print(f"  Places365 urban categories: {len(self.categories)}")

    def sample(self) -> str:
        return self.rng.choice(self.categories)


# ---------------------------------------------------------------------------
# SD v1.5 Generator
# ---------------------------------------------------------------------------
class SDGenerator:
    """
    Wraps the SD v1.5 pipeline with DSI style token injection.
    The S* embedding is injected into the tokenizer/text-encoder
    at initialisation time.
    """

    def __init__(self, cfg: dict, s_star_path: pathlib.Path, device: torch.device):
        try:
            from diffusers import StableDiffusionPipeline, DDIMScheduler
        except ImportError:
            print("ERROR: diffusers not installed.")
            print("  pip install diffusers==0.27.2 transformers==4.40.0 accelerate==0.29.3")
            sys.exit(1)

        model_id      = cfg["model"]["base"]
        dtype         = torch.float16 if cfg["model"]["dtype"] == "float16" else torch.float32
        placeholder   = cfg["style_token"]["placeholder"]
        self.device   = device
        self.dtype    = dtype
        self.cfg      = cfg

        print(f"Loading SD v1.5 pipeline: {model_id}")
        self.pipe = StableDiffusionPipeline.from_pretrained(
            model_id,
            torch_dtype      = dtype,
            safety_checker   = None,  # disabled for synthetic data generation
            requires_safety_checker = False,
        )
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe = self.pipe.to(device)
        self.pipe.enable_attention_slicing()  # memory efficiency

        # ---- Inject DSI style token ----------------------------------------
        self.pipe.tokenizer.add_tokens([placeholder])
        self.pipe.text_encoder.resize_token_embeddings(len(self.pipe.tokenizer))
        placeholder_id = self.pipe.tokenizer.convert_tokens_to_ids(placeholder)

        if s_star_path.exists():
            ckpt       = torch.load(s_star_path, map_location="cpu")
            token_emb  = ckpt["token"]  # [1, 768]
            embed_layer = self.pipe.text_encoder.get_input_embeddings()
            with torch.no_grad():
                embed_layer.weight[placeholder_id] = token_emb.squeeze(0).to(dtype)
            print(f"  DSI style token loaded from {s_star_path.name}  "
                  f"(id={placeholder_id}, norm={token_emb.norm().item():.3f})")
        else:
            print(f"  [WARN] S* checkpoint not found: {s_star_path}")
            print(f"         Generating without DSI style token (placeholder unused)")

        self.placeholder    = placeholder
        self.placeholder_id = placeholder_id

    def generate(
        self,
        prompt:          str,
        seed:            int,
        guidance_scale:  float,
        num_steps:       int,
        size:            tuple[int, int],
        negative_prompt: str,
    ) -> "PIL.Image":
        generator = torch.Generator(device=self.device).manual_seed(seed)
        result = self.pipe(
            prompt              = prompt,
            negative_prompt     = negative_prompt,
            num_inference_steps = num_steps,
            guidance_scale      = guidance_scale,
            width               = size[0],
            height              = size[1],
            generator           = generator,
        )
        return result.images[0]


# ---------------------------------------------------------------------------
# Grounding DINO Annotator
# ---------------------------------------------------------------------------
class GroundingDINOAnnotator:
    """
    Zero-shot 2D bounding box annotation using Grounding DINO.
    Applied post-generation to build the L4 COCO JSON.
    """

    def __init__(self, cfg: dict, device: torch.device):
        ann_cfg      = cfg["annotation"]
        self.model_id     = ann_cfg["model"]
        self.box_thr  = ann_cfg["box_threshold"]
        self.txt_thr  = ann_cfg["text_threshold"]
        self.device   = device
        self._model   = None
        self._proc    = None

    def _load(self):
        if self._model is not None:
            return
        try:
            from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
            self._proc  = AutoProcessor.from_pretrained(self.model_id)
            self._model = AutoModelForZeroShotObjectDetection.from_pretrained(
                self.model_id
            ).to(self.device)
            print(f"  Grounding DINO loaded: {self.model_id}")
        except Exception as e:
            print(f"  [WARN] Grounding DINO unavailable ({e}) — skipping annotation")

    def annotate(
        self,
        pil_image,
        class_name: str,
        image_id:   int,
        area_target: float,
        area_tol:    float,
    ) -> list[dict]:
        """
        Returns list of COCO-format annotation dicts for one image.
        Filters by class_name match and area proximity to target median.
        """
        self._load()
        if self._model is None:
            return []

        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        import torch

        text_query = f"{class_name}."
        inputs = self._proc(images=pil_image, text=text_query, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)

        results = self._proc.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            box_threshold  = self.box_thr,
            text_threshold = self.txt_thr,
            target_sizes   = [pil_image.size[::-1]],  # (H, W)
        )[0]

        anns      = []
        ann_id_offset = image_id * 1000  # simple unique ann_id
        W, H      = pil_image.size
        lo        = area_target * (1 - area_tol / 100)
        hi        = area_target * (1 + area_tol / 100)

        for i, (box, score) in enumerate(zip(results["boxes"], results["scores"])):
            x1, y1, x2, y2 = box.cpu().tolist()
            bw   = max(0.0, x2 - x1)
            bh   = max(0.0, y2 - y1)
            area = bw * bh
            if not (lo <= area <= hi):
                continue
            anns.append({
                "id":          ann_id_offset + i,
                "image_id":    image_id,
                "category_id": 1,  # will be overwritten by caller with correct class_id
                "bbox":        [round(x1, 1), round(y1, 1), round(bw, 1), round(bh, 1)],
                "area":        round(area, 1),
                "iscrowd":     0,
                "score":       round(float(score), 4),
            })
        return anns


# ---------------------------------------------------------------------------
# Main generation loop
# ---------------------------------------------------------------------------
def run_generation(cfg: dict, s_star_path: pathlib.Path):
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Output dirs
    img_dir  = WORKSPACE / cfg["output"]["images_dir"]
    img_dir.mkdir(parents=True, exist_ok=True)
    coco_dir = (WORKSPACE / cfg["output"]["coco_json"]).parent
    coco_dir.mkdir(parents=True, exist_ok=True)
    log_path = WORKSPACE / cfg["output"]["run_log"]
    log_path.parent.mkdir(parents=True, exist_ok=True)

    # Components
    prompt_builder = WordNetPromptBuilder(cfg)
    prompt_builder.show_prompts()

    places = PlacesSampler(
        categories_file = WORKSPACE / cfg["places"]["categories_file"],
        seed            = 42,
    )

    generator  = SDGenerator(cfg, s_star_path, device)
    annotator  = GroundingDINOAnnotator(cfg, device)

    gen_cfg       = cfg["generation"]
    ann_cfg       = cfg["annotation"]
    area_target   = ann_cfg["area_filter"]["target_median_px2"]
    area_tol      = ann_cfg["area_filter"]["tolerance_pct"]
    gen_size      = tuple(cfg["generation"]["image_size"])
    out_size      = tuple(cfg["generation"]["output_size"])
    guidance      = gen_cfg["guidance_scale"]
    num_steps     = gen_cfg["num_inference_steps"]
    neg_prompt    = gen_cfg["negative_prompt"]
    n_per_class   = cfg["volume"]["images_per_class"]
    classes_cfg   = cfg["volume"]["classes"]

    # COCO skeleton
    coco = {
        "info":        {"description": "BTL++ L4 Generative Cohort (SD v1.5 + DSI)",
                        "date_created": datetime.now().isoformat()},
        "categories":  [{"id": v["class_id"], "name": k, "supercategory": "object"}
                        for k, v in classes_cfg.items()],
        "images":      [],
        "annotations": [],
    }

    image_id  = 0
    ann_count = 0
    total_gen = n_per_class * len(classes_cfg)

    print(f"\nGenerating {total_gen:,} images ({n_per_class:,} per class) ...")

    for class_name, class_info in classes_cfg.items():
        class_id  = class_info["class_id"]
        class_dir = img_dir / class_name
        class_dir.mkdir(exist_ok=True)

        print(f"\n  Class: {class_name} (id={class_id})")

        for i in range(n_per_class):
            seed        = cfg["generation"]["seed_base"] + i
            places_scene = places.sample()
            prompt      = prompt_builder.build_prompt(class_name, places_scene)

            t0     = time.time()
            pil    = generator.generate(
                prompt          = prompt,
                seed            = seed,
                guidance_scale  = guidance,
                num_steps       = num_steps,
                size            = gen_size,
                negative_prompt = neg_prompt,
            )

            # Resize to output resolution
            from PIL import Image as _PIL
            if tuple(pil.size) != out_size:
                pil = pil.resize(out_size, _PIL.LANCZOS)

            # Save image
            img_fname   = f"l4_{class_name}_{i:05d}.png"
            img_path    = class_dir / img_fname
            pil.save(img_path, optimize=False)

            # COCO image entry
            rel_path    = img_path.relative_to(WORKSPACE).as_posix()
            coco["images"].append({
                "id":        image_id,
                "file_name": rel_path,
                "width":     out_size[0],
                "height":    out_size[1],
                "split":     class_name,
                "seed":      seed,
                "prompt":    prompt[:200],
                "places_scene": places_scene,
            })

            # Annotate with Grounding DINO
            raw_anns = annotator.annotate(pil, class_name, image_id, area_target, area_tol)
            for ann in raw_anns:
                ann["category_id"] = class_id
                ann["id"]          = ann_count
                coco["annotations"].append(ann)
                ann_count += 1

            elapsed = time.time() - t0
            if (i + 1) % 50 == 0 or i == 0:
                print(f"    [{i+1:4d}/{n_per_class}] seed={seed}  "
                      f"scene={places_scene:20s}  "
                      f"anns={len(raw_anns)}  t={elapsed:.1f}s")

            # Running COCO save every 100 images
            if (i + 1) % 100 == 0:
                _save_coco(coco, WORKSPACE / cfg["output"]["coco_json"])

            with open(log_path, "a") as f:
                f.write(json.dumps({
                    "image_id":    image_id,
                    "class":       class_name,
                    "seed":        seed,
                    "scene":       places_scene,
                    "prompt":      prompt[:200],
                    "n_anns":      len(raw_anns),
                    "elapsed_s":   round(elapsed, 2),
                }) + "\n")

            image_id += 1

    # Final COCO save
    _save_coco(coco, WORKSPACE / cfg["output"]["coco_json"])
    print(f"\n=== Generation complete ===")
    print(f"  Images generated:     {image_id:,}")
    print(f"  Annotations created:  {ann_count:,}")
    print(f"  COCO JSON:            {cfg['output']['coco_json']}")
    print(f"  Run log:              {cfg['output']['run_log']}")


def _save_coco(coco: dict, path: pathlib.Path):
    with open(path, "w") as f:
        json.dump(coco, f, indent=2)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="L4 Generative Cohort Generation")
    parser.add_argument("--config", type=pathlib.Path,
                        default=WORKSPACE / "phase2_generative/configs/l4_generation.yaml")
    parser.add_argument("--s_star", type=pathlib.Path,
                        default=WORKSPACE / "phase2_generative/outputs/dsi_token/S_star.pt",
                        help="Path to optimised DSI style token checkpoint")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    run_generation(cfg, s_star_path=args.s_star)


if __name__ == "__main__":
    main()
