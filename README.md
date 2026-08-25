# FES Clustering

Analysis workflow for free-energy surface (FES) basin detection, map
labeling, trajectory state assignment, and state-transition statistics.

## Requirements

- Python 3
- NumPy
- pandas
- SciPy
- scikit-learn
- Matplotlib

Install dependencies:

```bash
pip install numpy pandas scipy scikit-learn matplotlib
```

## Usage

Run with the default input file:

```bash
python FES_Clustering_github.py
```

Specify options as `key=value`:

```bash
python FES_Clustering_github.py dt=info_dat.csv run_ang=1 run_puc=1
```

Multiple input files can be supplied with:

```bash
python FES_Clustering_github.py dts="['traj1.csv','traj2.csv']"
```

## Analysis modes

- `run_ang`: torsional-angle analysis
- `run_dis`: distance analysis
- `run_puc`: puckering analysis
- `run_sp`: additional 2D coordinate analysis
- `motion`: optional motion/interval analysis

For puckering analysis, the default map file is `mp_p_label.npz`.
Keep this file outside the repository if it is large or dataset-specific.

## Repository contents

The repository should contain the analysis code and documentation.
Large trajectory files, input datasets, generated maps, and generated figures
should generally not be committed.

## License

Add the appropriate license for your project before public release.
