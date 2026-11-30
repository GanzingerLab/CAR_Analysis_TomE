# CAR-T immune synapse analysis

Python pipeline for analysing dual-colour live-cell TIRF microscopy of CAR-expressing cells interacting with CD19. The pipeline combines single-particle localization and tracking, cell segmentation, cluster detection, fluorescence quantification and analysis of colocalized CD19 and ZAP70 trajectories.

## Installation

The analysis is written in Python and is not tied to a particular operating system or editor. A Conda environment (for example, using Anaconda or Miniconda) is recommended to manage dependencies. Clone this repository and the dependencies using Git, either through GitHub Desktop or the command line. Use any Python development environment, such as Visual Studio Code, Spyder or another suitable editor.

The pipeline has been developed on Windows. Compatibility with Linux and macOS has not been verified; installation of external dependencies and filesystem paths may require platform-specific adjustments.

Dependencies:

- [SPIT](https://github.com/GanzingerLab/SPIT): image registration, localization, tracking and colocalization.
- [Picasso](https://github.com/jungmannlab/picasso): single-particle localization and image loading. Use a version compatible with SPIT.
- [naclib](https://github.com/edovanveen/naclib): registration-related dependency.
- [Immune cell TIRF analysis (postSPIT)](https://github.com/GanzingerLab/Inmune_cell_TIRF_analysis): cluster and cell-level analysis.

Follow the [SPIT setup instructions](https://wiki.amolf.nl/PCI/index.php/Setting_up_SPIT) and the installation instructions provided with this project. In a terminal with Conda available (for example, Anaconda Prompt on Windows), navigate to the SPIT repository directory and run:

```sh
conda env create -f environment.yml
conda activate SPIT
```

With the environment active, navigate to each cloned repository in turn and run `python -m pip install .` for Picasso and naclib, and `python -m pip install -e .` for SPIT and postSPIT. Also install:

```sh
python -m pip install largestinteriorrectangle ipykernel
```

Use the actual local folder names chosen when cloning. The analysis also imports NumPy, pandas, SciPy, scikit-image, tifffile, joblib, roifile, tqdm, Matplotlib and PyTables (for HDF files); these must be available in the same environment. A fully pinned dependency list is not provided here; confirm SPIT/Picasso compatibility before updating packages.

## Getting started

1. Open the repository folder in your preferred Python editor or navigate to it in a terminal.
2. Activate the SPIT environment and ensure that your editor or interactive Python kernel uses that environment. In VS Code, use **Python: Select Interpreter**; in other editors, select the corresponding Python interpreter or kernel.
3. Set the raw-data path and registration settings in `1. SPIT.py`, and the processed-data path in `settings.py`. Adapt the example paths to your operating system and local data directories.
4. Execute the numbered scripts in the order below. The `#%%` markers delimit sections that can be run individually in compatible editors (such as VS Code with the Python and Jupyter extensions, or Spyder). In other environments, execute the corresponding sections manually; do not run the entire first script before segmentation. **Run only the registration section of script 1 first; return to its localization/tracking section after script 2.**

| Script | Purpose |
| --- | --- |
| `1. SPIT.py` | Register images; after segmentation, localize, filter, track and colocalize spots. |
| `2. segmentation.py` | Generate static cell ROIs, dynamic masks and segmentation QC overlays. |
| `3. cell_analysis.py` | Detect clusters, exclude spots within clusters, retrack and recolocalize; select colocalized tracks. |
| `4. speeds_intensity_directionality.py` | Extract track velocity, fluorescence and radial directionality measurements. |
| `5. Whole_synapse_integrated_intensity_and_cluster_level_analysis.py` | Quantify spot, cluster and total detected fluorescence per cell and frame. |
| `6. average_tracks.py` | Align tracks to colocalization onset and plot average time courses. |
| `7. plotting.py` | Compare experimental conditions using exploratory plots and statistical tests. |

## Repository structure

```text
CAR_Analysis_TomE/
├── settings.py
├── 1. SPIT.py
├── 2. segmentation.py
├── 3. cell_analysis.py
├── 4. speeds_intensity_directionality.py
├── 5. Whole_synapse_integrated_intensity_and_cluster_level_analysis.py
├── 6. average_tracks.py
├── 7. plotting.py
├── segmentation/          # reusable segmentation functions
├── analysis/              # track, intensity, averaging, metadata and plotting functions
├── README.md
└── TUTORIAL.md
```

Most user-adjustable parameters are in `settings.py`; SPIT-specific settings remain in script 1 and figure-specific choices remain in scripts 6 and 7. The analysis assumes CD19 in the 638 nm channel (`ch0`) and ZAP70 in the 488 nm channel (`ch1`).

## Tutorial and outputs

See **[TUTORIAL.md](TUTORIAL.md)** for the data layout, execution order, parameter descriptions, analysis methodology, output files and interpretation of measurements. Inspect segmentation and cluster overlays before analysing a full dataset. Keep raw images and generated results outside this code repository.

