# SceneTxt3D

SceneTxt3D provides a comprehensive data generation pipeline for building large-scale synthetic 3D scene-text datasets.

- **GenScene_modified**: Operates on Hypersim and similar 3D scene corpora, finds text-friendly surfaces, projects text back into the scene, and emits rich annotations.

The tooling stack offers reusable text rendering, OpenGL projection, and color adaptation utilities, so you can tailor the workflow to your project needs.

<p align="center">
	<img src="img/DataAug.png" alt="SceneTxt3D end-to-end generation pipeline">
	<br />
	SceneTxt3D’s end-to-end generation pipeline.
</p>

<p align="center">
	<img src="img/Data_row_compress.png" alt="SceneTxt3D dataset sample entry">
	<br />
	Sample entry from the SceneTxt3D dataset showing the image, OCR annotations, character-level masks, and normal maps.
</p>

## Highlights
- **Normal-guided scene composition**: `utils/find_inscribe_modified.py` analyzes normal and depth maps to locate connected planar regions and maximal inscribed rectangles, avoiding text pasted across objects.
- **Diverse text assets**: `Gen2.py` supports multiple strings/fonts, adjustable line spacing, optional arc distortion, and integrates `wand` plus `ImageTransformer` to produce 2D/3D masks.
- **OpenGL 3D projection**: `utils/OpenGL_function.py` performs GPU-driven 3D rotation, perspective projection, and anti-aliasing.
- **Automatic color harmonization**: Text colors are sampled in HSV/RGB space according to local brightness and surface normals, with multiple blend modes available (see `bend_mode.md`).
- **Rich annotations**: The scene pipeline exports composite RGB images, binary/normal masks, bounding boxes, metadata JSON, and optional captions via InternVL3-8B.
- **Batch and headless support**: Includes reference scripts for workstation (`run_local_GenScene.sh`) and headless server (`run_remote_GenScene.sh`) setups, plus an optional debug mode for intermediate outputs.

## Project Layout
```
SceneTxt3D/
├── Gen2.py                 # Text asset dataset generator
├── GenScene_modified.py    # Scene text synthesis driver
├── Gen_Scene.py            # Single-scene experimentation script
├── run_local_GenScene.sh   # Local batch runner
├── run_remote_GenScene.sh  # Headless/Xvfb batch runner
├── test_create_text_img.py # Text mask quick test
├── utils/                  # Core algorithms and helpers
│   ├── find_inscribe*.py   # Planar region detection & rectangles
│   ├── OpenGL_function.py  # OpenGL projection & rendering
│   ├── InternVL.py         # Captioning model wrapper
│   └── ...
├── playground/             # OpenGL/tooling sandbox
└── bend_mode.md            # Blend-mode reference
```
> **Required resources**:
> - `fonts/english_ttf/`: Font repository (prepared externally).
> - `GenScene_textset/`: Scene-text CSVs such as `one_texts.csv`, `two_texts.csv`.
> - Hypersim-compatible assets (`frame.*.color.jpg`, `frame.*.normal_bump_cam.png`, `frame.*.depth_meters.png`).

## System Requirements
- Python 3.10 (using a virtual environment is recommended).
- NVIDIA GPU with matching CUDA toolkit (≥24 GB VRAM suggested when captioning with InternVL).
- OpenGL 3.3 or newer; headless servers require `Xvfb` or EGL.
- ImageMagick for the `wand` binding (set `MAGICK_HOME`/PATH accordingly).
- Sufficient disk throughput and capacity (TB-scale for large exports).

## Python Dependency Installation
```bash
pip install -U pip setuptools wheel
pip install opencv-python numpy pillow tqdm pyopengl PyOpenGL-accelerate
pip install wand imageio transformers accelerate huggingface_hub sentencepiece
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```
> Compile-from-source variants (e.g., GPU PyOpenGL) or custom CUDA versions may require additional steps—refer to each project’s documentation.

## Data Preparation Checklist
1. **Hypersim root**: Set `root = Path(...)` inside `GenScene_modified.py`.
2. **Text lists**: Place CSVs under `GenScene_textset/`; the first column contains the strings to render.
3. **Fonts**: Populate `fonts/english_ttf/*.ttf`; Gen2 also scans this `FONT_DIR`.
4. **HuggingFace token** (optional): Run `huggingface-cli login` if you plan to use InternVL captions.

## Quick Start

### Generate scene-text composites (GenScene)
```bash
python GenScene_modified.py --num_data 100 --check_inside False
```
- `--num_data`: Number of samples to produce.
- `--check_inside`: When `True`, emits detailed intermediate assets (handy for debugging).

Default output layout with `num_vocabs='two'` (`['one', 'two']`):
```
Syn3DTxt_scene_two_words/
├── images/        # Composite RGB images
├── Bboxs/         # Reference images with text bounding boxes
├── normal_mask/   # Surface-normal masks covering text
├── binary_mask/   # Binary masks of text regions
├── normals/       # Original normal maps (backup)
├── metadatas/     # JSON metadata (text/font/angles/caption...)
└── debug/         # Populated when --check_inside=True
```
Each `metadatas/{id}.json` stores rendered strings, fonts, theta/phi angles, Hypersim source path, compressed bounding boxes, and captions (if enabled).

## Batch Scripts
- `run_local_GenScene.sh`: Launches large jobs on a workstation with a display (defaults to 70k samples).
- `run_remote_GenScene.sh`: Starts headless jobs, including `Xvfb` setup.
Adjust `--num_data`, output directories, and log paths as needed.

## Additional Utilities
- `Gen_Scene.py`: Single-scene workflow for algorithm tuning.
- `playground/`: Scratch space for OpenGL experiments and tooling.
- `utils/`: Core helpers largely adapted from [theohsiung/SynTxt-Gen](https://github.com/theohsiung/SynTxt-Gen).

## Troubleshooting
- **Font loading failures**: Verify `.ttf` integrity and paths; some fonts require specific locale support.
- **GLUT initialization errors**: Install `xvfb` on headless servers and run via `run_remote_GenScene.sh`.
- **wand policy issues**: Edit ImageMagick `policy.xml` to allow `MVG/TTF` formats.
- **CUDA out of memory**: Captioning is memory-intensive; disable captions, lower batch sizes, or use a larger GPU.
- **Black backgrounds/text (Gen2 arc mode)**: The script halves curvature automatically; adjust the `arc_angle` range if the issue persists.

## Attribution
- Scene assets: [Hypersim](https://github.com/apple/ml-hypersim) (follow the original license).
- Gen2 text asset module: Adapted from [theohsiung/SynTxt-Gen](https://github.com/theohsiung/SynTxt-Gen).
- Captioning model: [OpenGVLab/InternVL3-8B](https://huggingface.co/OpenGVLab/InternVL3-8B).

Contributions and suggestions are welcome—feel free to open an issue or submit a PR to improve the pipeline and documentation.
