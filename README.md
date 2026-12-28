# Zero-shot building extraction with SAM 3

A Python pipeline that turns aerial images into building polygons. It uses the foundation model SAM 3 with the text prompt "building" and needs no training data. The project also tests whether a height filter improves the result.

![Building polygons in Ingolstadt-Haunwöhr](images/ndsm_filter_haunwoehr.jpg)

*Test area Ingolstadt-Haunwöhr. Blue: polygons that were kept. Magenta: polygons removed by the height filter. Aerial image: Bayerische Vermessungsverwaltung – www.geodaten.bayern.de, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), edited.*

## Result

The height filter hardly changes the overall accuracy. It removes polygons with a mean height below 1.5 m, but these make up only 0.29 % of the predicted area. A filter also cannot recover buildings that SAM 3 missed.

| Held-out test areas | Area precision | Area recall | Area F1 |
| --- | --- | --- | --- |
| SAM 3 | 0.815 | 0.811 | 0.807 |
| SAM 3 + height filter | 0.816 | 0.810 | 0.807 |

The values are means over four test areas in Bavaria (urban, suburban, rural, industrial). All parameters were fixed on four other areas. The reference data are official building footprints.

## How it works

1. Download aerial images (DOP20, 20 cm) and derive building heights (nDSM) from a surface and a terrain model.
2. Split the image into overlapping tiles and run SAM 3 on each tile.
3. Convert the masks into polygons and remove duplicates.
4. Optionally remove polygons that are too low.
5. Export to GeoPackage and compare with the reference footprints.

## Installation

The tests need no GPU and no model weights:

```bash
pip install -e ".[dev]"
python -m pytest -q
```

To run SAM 3 you need an NVIDIA GPU, access to the `facebook/sam3` weights on Hugging Face and a separate environment. The environment was tested on Windows with CUDA 12.8.

```bash
mamba env create -f environment-sam31.yml
mamba activate geosam-sam31
pip install --no-deps -e .

git clone https://github.com/facebookresearch/sam3.git external/sam3
git -C external/sam3 checkout 2814fa619404a722d03e9a012e083e4f293a4e53
pip install -e external/sam3

hf auth login
hf download facebook/sam3 sam3.pt
```

The image download uses a WCS of the Bavarian surveying agency that requires a login. Copy `.env.example` to `.env` and enter your own credentials.

## Usage

Download the images and heights for one area (coordinates in EPSG:25832):

```bash
python scripts/download_dop20_aoi.py --minx 691000.1 --miny 5335000.1 --maxx 691250.1 --maxy 5335250.1 --tile-preset medium --output-dir data/input/example
python scripts/download_ndsm_aoi.py --minx 690936.1 --miny 5334936.1 --maxx 691314.1 --maxy 5335314.1 --output-dir data/input/example/elevation
```

Extract buildings with the height filter:

```bash
python scripts/run_local_pipeline.py --dop-raster data/input/example/out.vrt --ndsm-raster data/input/example/elevation/ndsm.tif --ndsm-min 1.5 --prompt building --checkpoint path/to/sam3.pt --device cuda --tile-preset medium --score-threshold 0.3 --min-polygon-area-m2 4.0 --output data/results/example.gpkg
```

Reproduce the evaluation. The reference footprints must be downloaded first, the expected paths are in the config file:

```bash
python scripts/run_aoi_experiments.py --config configs/evaluation/building_matrix.json --split oos --checkpoint path/to/sam3.pt --device cuda
python scripts/run_building_evaluation_matrix.py --config configs/evaluation/building_matrix.json
```

## Structure

| Folder | Content |
| --- | --- |
| `src/geosam` | Pipeline: download, tiling, SAM 3 adapter, polygons, evaluation |
| `scripts` | Command line tools |
| `configs` | Test areas and evaluation settings |
| `tests` | Unit tests |

## Limitations

- Only Bavaria was tested, with four held-out areas of 800 m × 800 m.
- Results depend on the definition of a building. The official footprints also contain garages and sheds.
- SAM 3 is used as it is, without fine-tuning.

## Background

I built this pipeline for my student research project in Geovisualisation at the Technical University of Applied Sciences Würzburg-Schweinfurt (THWS). The project was submitted in August 2026. This repository contains the code as submitted, tagged `v1.0`. It was made public in December 2026 as a single commit, so the commit date is not the date of the work.

**Use of AI tools:** An earlier proof of concept was developed with Claude. I used OpenAI Codex to analyse its architecture and plan the rebuild. I then rebuilt the pipeline step by step in a new repository, and checked and adapted the suggestions along the way.

## Licence

The code is available under the [MIT License](LICENSE). SAM 3 and its weights have their own licence from Meta. No geodata or model weights are included, except for the example image above.
