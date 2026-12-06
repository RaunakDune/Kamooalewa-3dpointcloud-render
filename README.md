# Kamo'oalewa 3D reconstruction from Tianwen-2 imagery

Scripts that turn CNSA's Tianwen-2 approach video of the asteroid 469219 Kamo'oalewa into a scaled 3D point cloud and a high-poly mesh, using COLMAP structure from motion and multi-view stereo.

![Shaded six-view render of the Poisson mesh](docs/mesh_preview.png)

## View it in your browser

Two interactive views are at [huggingface.co/spaces/RonInDune/kamooalewa-3d](https://huggingface.co/spaces/RonInDune/kamooalewa-3d): the full 47.6 M point cloud, streamed level by level with [Potree](https://github.com/potree/potree), and the surface mesh in three.js, unlit with the photo colours or shaded. The point cloud shows dark or see-through patches where areas were in shadow or seen too rarely to measure; the mesh spans those areas with an interpolated surface.

## Download the models

The meshes, point clouds and COLMAP model are on Hugging Face at [RonInDune/kamooalewa-3d-reconstruction](https://huggingface.co/datasets/RonInDune/kamooalewa-3d-reconstruction) (3.5 GB in total). Start with `meshes/kamooalewa_poisson_2M.ply` (54 MB); the full 68 M-face mesh is 1.84 GB.

```bash
hf download RonInDune/kamooalewa-3d-reconstruction --repo-type dataset --include "meshes/kamooalewa_poisson_2M.ply" --local-dir .
```

## Source data

The input is the CNSA/PEC video released on 2026-12-05 (`Kamooalewa from its Tianwen-2 mission providing a very close look at the rocky body CNSA PEC 2026120503.mp4`). It is 2048 × 2048 at 30 fps, 109.6 s long, and covers 2026-11-20 08:57 to 12:57 spacecraft time as the spacecraft closes from about 300 m to about 9 m. The video is not included here. Put your copy at `work/video.mp4`.

The video is a time-lapse: each spacecraft image is held for about six video frames, and a red overlay gives the frame index, focus setting, exposure, range in metres and timestamp. Removing the repeats leaves 549 distinct images. Because the camera hardly moves while the asteroid turns under a fixed Sun, the lighting on any given patch changes from frame to frame.

## Results

| | |
|---|---|
| Frames registered | 528 of 549, in one model. The 21 missing frames (`kam_0495` to `kam_0515`) are the closest pass, at about 9 to 20 m, and matched no other frame. |
| Reprojection error | 0.55 px mean, 397,609 sparse points |
| Cameras | One SIMPLE_RADIAL camera per focus setting (F3, F4, F5). The focal length came out at about 18,200 px, a 6.4° field of view, for all three. |
| Scale | From the overlay range on the 300 m frames. The other range bands then agree with the overlay: 97.7 vs 99 m, 31.3 vs 34 m, 19.4 vs 19.5 m. |
| Size | About 30 × 19.5 × 13.8 m along the principal axes of the mesh, and 30 m from tip to tip. The dense points reach both tips (29.96 m along the long axis), so the mesh is not extending them, though the tips are sparser because they were only seen from far away. Press reports of Tianwen-2's first images put the asteroid at roughly 16 to 20 m across, which matches the middle axis here. |
| Dense cloud | 47.6 M points with colour and normals. All lie within 18.2 m of the centre. |
| Mesh | Poisson, depth 12: 68.3 M faces after removing small fragments, with 2 M and 250 k face copies. A COLMAP Delaunay mesh (4.0 M faces) is also produced. |
| Coverage | About 99% of directions from the centre have surface points. A small patch near one end of the spin axis was never seen, so the Poisson surface there is interpolated. |

Detail varies with how close the camera got: sub-centimetre where the close-up frames looked, about 1.2 cm per pixel on faces seen only from 300 m.

| Sparse model and camera path | Dense point cloud |
|---|---|
| ![Camera centres around the sparse cloud](docs/sparse_cameras.png) | ![Six views of the dense point cloud](docs/dense_points.png) |

The camera path is drawn in the asteroid's frame, so the asteroid's rotation shows up as cameras circling it.

## Pipeline

Each step reads and writes under a working folder (`--work`, default `./work`). `data/frames_metadata.csv` records the frame list and the overlay readings from the published run, so steps 1 and 3 only need rerunning to check or change them.

| Step | Script | What it does |
|---|---|---|
| 1 | `01_find_unique_frames.py` | Finds the 549 distinct frames: ffmpeg `mpdecimate`, then drops near-duplicates. Writes the frame list. |
| 2 | `02_extract_frames.py` | Writes those frames to `work/images/kam_0001.png ... kam_0549.png`. |
| 3 | `03_read_overlay.py` | Reads the overlay with Tesseract: index, focus, exposure, range, time. Repairs misread timestamps from their neighbours and fills gaps in the focus setting. |
| 4 | `04_make_masks.py` | Masks out the logos, overlay text, sky and deep shadow, and trims 5 px off the asteroid's outline so silhouette edges are not matched as surface features. |
| 5 | `05_make_pairs.py` | Lists about 18 k image pairs to match: neighbours, every far frame against every other, and links between the range bands. |
| 6 | `06_sparse.py` | pycolmap: SIFT features, matching, incremental mapping. `--device cuda --exhaustive` matches every pair instead. |
| 7 | `07_scale_to_metres.py` | Scales the model to metres, centres it on the asteroid, and writes binary, text and PLY versions. |
| 8 | `08_dense.sh` | COLMAP CLI with CUDA: undistortion of images and masks, patch-match stereo, masked fusion, Poisson and Delaunay meshes. |
| 9 | `09_decimate.py` | Removes small fragments and decimates the Poisson mesh to 2 M and 250 k faces. |
| 10 | `10_render_preview.py` | Shaded six-view render of a mesh, headless. |

```bash
pip install -r requirements.txt          # plus ffmpeg and tesseract on PATH
python scripts/02_extract_frames.py
python scripts/04_make_masks.py
python scripts/05_make_pairs.py
python scripts/06_sparse.py              # add --device cuda --exhaustive on a GPU
python scripts/07_scale_to_metres.py
bash scripts/08_dense.sh work 0          # GPU ids, e.g. "1,2" for two GPUs
python scripts/09_decimate.py
python scripts/10_render_preview.py work/dense/kamooalewa_poisson_250k.ply docs/mesh_preview.png
```

`environment-dense.yml` creates an environment with a CUDA build of COLMAP from conda-forge for step 8. The published run used pycolmap 4.2.1 for steps 6 and 7 and COLMAP 3.13.0 for step 8.

### Settings and timings from the published run

- Steps 1 to 7 ran on a 2-core CPU with no GPU: 43 min of feature extraction (up to 6,000 SIFT features per image), 21 min of matching over 17,906 pairs, and 50 min of mapping.
- Step 8 ran on two Tesla P40 GPUs at 1600 px with 12 source views per image. Depth maps took 2 h 49 min, fusion 4 min, the Poisson mesh 19 min and the Delaunay mesh 25 min. The last two run on the CPU.
- Step 9 needs about 35 GB of RAM for the full mesh and took 21 min on one core.

## Notes

- Splatting or NeRF methods can use the camera poses from step 7. Use a variant with per-image appearance embeddings, such as Splatfacto-W, because the lighting changes between frames.
- Step 5's frame-index boundaries for the far, mid-range and close-up groups are fixed to this video's 549-frame list.
- A few overlay readings are still wrong after OCR, mostly range and exposure. Step 7 uses the median over many frames, so isolated misreads do not move the scale.

## Credit and license

The source imagery is from the China National Space Administration (CNSA) and its Lunar Exploration and Space Engineering Center (PEC). Credit CNSA when you use the images or anything reconstructed from them.

The code in this repository is released under the MIT License. `LICENSE` also carries the CNSA/PEC credit, which applies to the imagery, the files derived from it in `data/` and `docs/`, and the reconstructed models.
