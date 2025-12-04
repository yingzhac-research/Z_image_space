import os
import sys
from datetime import datetime

import gradio as gr
from gradio_client import Client


# Example prompts (keep in sync with app.py if possible)
examples = [
    [
        "Young Chinese woman in red Hanfu, intricate embroidery. Impeccable makeup, red floral forehead pattern. "
        "Elaborate high bun, golden phoenix headdress, red flowers, beads. Holds round folding fan with lady, trees, "
        "bird. Neon lightning-bolt lamp, bright yellow glow, above extended left palm. Soft-lit outdoor night "
        "background, silhouetted tiered pagoda, blurred colorful distant lights."
    ],
    [
        "A majestic dragon soaring through clouds at sunset, scales shimmering with iridescent colors, detailed fantasy art style"
    ],
    [
        "Cozy coffee shop interior, warm lighting, rain on windows, plants on shelves, vintage aesthetic, photorealistic"
    ],
    [
        "Astronaut riding a horse on Mars, cinematic lighting, sci-fi concept art, highly detailed"
    ],
    [
        "Portrait of a wise old wizard with a long white beard, holding a glowing crystal staff, magical forest background"
    ],
    [
        "Cyberpunk street at night in Shanghai, neon signs in Chinese characters, wet reflective pavement, people with futuristic outfits, cinematic, 4k"
    ],
    [
        "Ultra detailed snowy mountain landscape at sunrise, low clouds in the valley, warm golden light, photorealistic"
    ],
    [
        "Studio portrait of a tabby cat wearing round glasses and a tiny sweater, softbox lighting, shallow depth of field"
    ],
]


# Ensure Unicode output works on Windows terminals.
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def save_images(images, used_seeds, output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    for index, image in enumerate(images):
        filename = f"{timestamp}_img{index + 1}.png"
        out_path = os.path.join(output_dir, filename)

        # `image` can be:
        # - a PIL.Image
        # - a local path (str)
        # - a dict from a Gallery component, e.g. {"image": {"path": "...", ...}, "caption": ...}
        if hasattr(image, "save"):
            image.save(out_path)
            print(f"Saved: {out_path}")
            continue

        img_path = None
        if isinstance(image, (str, os.PathLike)):
            img_path = str(image)
        elif isinstance(image, dict):
            inner = image.get("image") or image
            if isinstance(inner, dict):
                img_path = inner.get("path") or inner.get("url")
            elif isinstance(inner, (str, os.PathLike)):
                img_path = str(inner)

        if img_path:
            from PIL import Image

            Image.open(img_path).save(out_path)
            print(f"Saved: {out_path}")
        else:
            print(f"Skipping unknown image format at index {index}: {type(image)}")

    print(f"Seeds used: {used_seeds}")


def call_remote_space(
    prompt,
    negative_prompt,
    height,
    width,
    num_inference_steps,
    guidance_scale,
    seed,
    randomize_seed,
):
    """
    Wrap the remote Space call so Gradio can use it.
    """
    # Space that runs the Z-Image UI; change if needed.
    space_id = "yingzhac/Z_image_NSFW"
    client = Client(space_id)

    images, used_seeds = client.predict(
        prompt,
        negative_prompt,
        int(height),
        int(width),
        int(num_inference_steps),
        float(guidance_scale),
        int(seed),
        bool(randomize_seed),
        api_name="/generate_image",
    )

    # Also save to local disk
    save_images(images, used_seeds)

    return images, used_seeds


def main():
    with gr.Blocks(title="Z-Image Client UI") as demo:
        gr.Markdown(
            """
            # Z-Image Remote Client

            本页面在本地运行 UI，但实际推理在 Hugging Face Space
            (`yingzhac/Z_image_NSFW`) 的 GPU 上完成。
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                prompt = gr.Textbox(
                    label="Prompt",
                    value="A beautiful portrait photo of a woman, 4k, highly detailed",
                    lines=4,
                )

                negative_prompt = gr.Textbox(
                    label="Negative Prompt",
                    value="",
                    lines=3,
                )

                with gr.Row():
                    height = gr.Slider(
                        minimum=512,
                        maximum=2048,
                        value=1024,
                        step=64,
                        label="Height",
                    )
                    width = gr.Slider(
                        minimum=512,
                        maximum=2048,
                        value=1024,
                        step=64,
                        label="Width",
                    )

                with gr.Row():
                    num_inference_steps = gr.Slider(
                        minimum=1,
                        maximum=20,
                        value=9,
                        step=1,
                        label="Inference Steps",
                    )

                guidance_scale = gr.Slider(
                    minimum=0.0,
                    maximum=7.0,
                    value=0.0,
                    step=0.1,
                    label="CFG Guidance Scale",
                )

                with gr.Row():
                    seed = gr.Number(
                        label="Seed",
                        value=42,
                        precision=0,
                    )
                    randomize_seed = gr.Checkbox(
                        label="Randomize Seed",
                        value=False,
                    )

                generate_btn = gr.Button("Generate", variant="primary")

            with gr.Column(scale=1):
                output_images = gr.Gallery(
                    label="Generated Images",
                    columns=2,
                    rows=2,
                    preview=True,
                )
                used_seeds = gr.Textbox(
                    label="Seeds Used (base, 2x, 3x, 4x)",
                    interactive=False,
                )

        gr.Markdown("### Example Prompts")
        gr.Examples(
            examples=examples,
            inputs=[prompt],
            cache_examples=False,
        )

        generate_btn.click(
            fn=call_remote_space,
            inputs=[
                prompt,
                negative_prompt,
                height,
                width,
                num_inference_steps,
                guidance_scale,
                seed,
                randomize_seed,
            ],
            outputs=[output_images, used_seeds],
        )

        prompt.submit(
            fn=call_remote_space,
            inputs=[
                prompt,
                negative_prompt,
                height,
                width,
                num_inference_steps,
                guidance_scale,
                seed,
                randomize_seed,
            ],
            outputs=[output_images, used_seeds],
        )

    # Launch local Gradio UI in browser
    demo.launch(inbrowser=True, show_error=True)


if __name__ == "__main__":
    main()
