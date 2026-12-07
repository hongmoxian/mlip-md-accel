# Speedups relative to original FP64 MACE on V100

Both tables use the same original MACE timing for a given model, system and ensemble. The reference is the median over short timing windows. The optimized timings cover 5,000 steps per window. Each ratio divides the unrounded reference time by the unrounded optimized time. All times are milliseconds per complete MD step. Cu contains 108 atoms and Au/water contains 192. NPT uses a fully flexible cell.

## 5+4

| Model | System | Ensemble | Original MACE | ASE | ASE speedup | LAMMPS | LAMMPS speedup |
|---|---|---|---:|---:|---:|---:|---:|
| Small | cu | NVE | 28.080 | 2.474 | 11.35× | 2.394 | 11.73× |
| Small | cu | NPT | 28.918 | 4.722 | 6.12× | 2.419 | 11.95× |
| Small | au-water | NVE | 33.250 | 4.163 | 7.99× | 3.865 | 8.60× |
| Small | au-water | NPT | 35.022 | 6.974 | 5.02× | 3.666 | 9.55× |
| Medium | cu | NVE | 52.089 | 4.264 | 12.22× | 4.158 | 12.53× |
| Medium | cu | NPT | — | 6.591 | — | 4.186 | — |
| Medium | au-water | NVE | 70.387 | 7.518 | 9.36× | 7.005 | 10.05× |
| Medium | au-water | NPT | — | 10.253 | — | 6.553 | — |

[Optimized timing windows](timings-no-xl.csv).

## 5+4 with XL and shared spline rows

| Model | System | Ensemble | Original MACE | ASE | ASE speedup | LAMMPS | LAMMPS speedup |
|---|---|---|---:|---:|---:|---:|---:|
| Small | cu | NVE | 28.080 | 2.222 | 12.64× | 1.790 | 15.69× |
| Small | cu | NPT | 28.918 | 4.485 | 6.45× | 2.177 | 13.28× |
| Small | au-water | NVE | 33.250 | 2.452 | 13.56× | 2.276 | 14.61× |
| Small | au-water | NPT | 35.022 | 4.098 | 8.55× | 2.359 | 14.85× |
| Medium | cu | NVE | 52.089 | 4.283 | 12.16× | 3.092 | 16.84× |
| Medium | cu | NPT | — | 5.356 | — | 3.387 | — |
| Medium | au-water | NVE | 70.387 | 4.539 | 15.51× | 4.310 | 16.33× |
| Medium | au-water | NPT | — | 6.845 | — | 4.718 | — |

[Optimized timing windows](timings-xl.csv).

## Reference protocol

The fixed-cell NVE reference uses the official MACE calculator with the project Verlet driver. Each of the 16 windows per model and system has 16 warmup steps and 64 timed steps. The eight start indices appear twice. [Original MACE NVE timing windows](original-mace-nve-windows.csv).

For Small NPT, ASE MTK uses the official calculator. Each of six windows has five warmup steps and either 72 timed steps for Cu or 96 for Au/water. Medium NPT has optimized timings only. [Cu reference](../npt/mace-cu.json) · [Au/water reference](../npt/mace-au.json).
