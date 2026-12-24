# ShellFF CUDA water r-RESPA on RTX 3080

The [starting frame](start.extxyz) is the first configuration from the relaxed NaCl solution example. It was replicated 3 × 3 × 2 with unique fragment IDs. Each simulation has 1,008 waters, 72 Na⁺ and 72 Cl⁻ in a 41.4 × 41.4 × 27.6 Å periodic cell. Initial velocities use seed 8 and a 300 K target. The applied field is +0.01 V/Å along z. ShellFF v3 parameters, charge transfer, mutual polarization and the field are active throughout. The production mesh spacing is 0.65 Å, with order six, mixed precision, PCG tolerance 1e-10 and XL tolerance 0.001. All rates refer to one continuous trajectory.

## Run the benchmark

Use the [CUDA build instructions](../../docs/shellff_guide.md#cuda-backend-for-3d-periodic-md) and run these commands from the repository root. The bundled 176-atom frame is replicated by the scripts. No local trajectory files are required. Its saved partial charges are for inspection. Each new trajectory initializes its own charge state.

```bash
export RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
frame=benchmarks/cuda_water/start.extxyz
for n in 1 2 3; do
    options=()
    if [ "$n" -gt 1 ]; then options+=(--water-predictor); fi
    python benchmarks/periodic_md.py --nacl-frame "$frame" --backend cuda-mixed \
      --cuda-md --nve --respa-inner "$n" "${options[@]}" --spme-grid-spacing 0.65 \
      --pcg-tol 1e-10 --xl-charge-tol 1e-3 --xl-kappa 0.8 \
      --warmup $((48 / n)) --block $((384 / n)) --blocks 8
done
python benchmarks/validate_cuda_respa.py "$frame" --inner 1 2 3
```

The timing CLI counts outer steps, so the loop changes the block length to keep the simulated interval fixed. The validation CLI counts inner steps for both `--block` and `--interval`. These commands run the current build sequentially. The previous packed wheel was an intermediate local build. Its archived measurements are included for comparison. Binaries are excluded.

## Matched timing

[Raw timings and accuracy samples](comparison.txt) were obtained with the previous packed wheel and the installed r-RESPA wheel. All four trajectories used the same 0.25 fs integration interval without a thermostat, with XL kappa 0.8. The split paths also used the local water predictor. Each run advanced 48 warmup substeps and eight timed blocks of 384 substeps. Only one trajectory ran at a time, with the order reversed on alternating blocks. Times include a synchronized snapshot per block, exclude startup and file output, and keep every timed block.

| Path | Outer fs | Timed inner steps | Full evaluations | Simulated fs | Wall s | Inner/s | Full/s | ns/day | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Previous packed wheel | 0.25 | 3,072 | 3,072 | 768 | 1.9732 | 1,557 | 1,557 | 33.63 | 1.00× |
| New single step | 0.25 | 3,072 | 3,072 | 768 | 1.8583 | 1,653 | 1,653 | 35.71 | 1.06× |
| Two inner steps | 0.50 | 3,072 | 1,536 | 768 | 0.9755 | 3,149 | 1,575 | 68.02 | 2.02× |
| Three inner steps | 0.75 | 3,072 | 1,024 | 768 | 0.6726 | 4,567 | 1,522 | 98.65 | 2.93× |

The previous 1,566 steps/s result used shorter blocks. Its rerun here gave 1,557 steps/s. The original wheel did not expose a launch counter. It had zero rejections and one full evaluation per timed step. The new engine counts all submitted full evaluations, including initialization and any rejected batches, and timing uses the difference after warmup. The default integrator still uses one substep. The new single-step speedup comes from GPU neighbor compaction and the water force kernel. The split paths reduce the frequency of full force and charge updates.

## Independent 1.152 ps checks

The four accuracy sections of `comparison.txt` follow the row order below. Each trajectory advanced 4,608 inner steps. Every 96 fs, the same positions were evaluated with double-precision PCG and 0.35 Å SPME. Values below are maxima over the initial and 12 sampled frames. Force RMSE includes all Cartesian components. The final total energy change uses converged PCG at the production mesh for both endpoints, including the applied field. All four trajectories had zero fallbacks and sampled absolute net charge below 8e-15 e.

| Path | Max XL residual | Max charge error, e | Max ion error, e | Force RMSE, eV/Å | Final ΔE, meV/atom |
|---|---:|---:|---:|---:|---:|
| Previous | 0.000587 | 0.000514 | 0.00000924 | 0.000959 | −0.00422 |
| New single step | 0.000587 | 0.000514 | 0.00000924 | 0.000959 | −0.00456 |
| Two inner steps | 0.000395 | 0.000702 | 0.0000715 | 0.000766 | +0.0522 |
| Three inner steps | 0.000932 | 0.00206 | 0.000310 | 0.00203 | +0.171 |

The residual measures the coupled charge and dipole equations. It does not bound individual charge errors or the integration error. Use two substeps for initial ion studies and compare against single-step dynamics.

## Longer checks

[The continuous test](../validate_cuda_respa.py) samples a converged PCG reference every 1.008 ps at 0.65 Å. Each completed trajectory has 40,320 accepted integration substeps. The 10.08 ps runs read the GPU state every 48 fs and include those transfers and all slow blocks in the MD times. Strict reference calls and cooling pauses between samples were outside MD times. Langevin uses 300 K, friction 0.01/fs and seed 10.

| Path | XL kappa | Time | Fallbacks | Max residual | Sampled T, K | Max ion error, e | Max force RMSE, eV/Å |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Two, Langevin](bath2.txt) | 0.80 | 10.08 ps | 0 | 0.000445 | 295–308 | 0.000113 | 0.00114 |
| [Three, Langevin](bath3-k84.txt) | 0.84 | 10.08 ps | 0 | 0.000976 | 298–308 | 0.000349 | 0.00255 |
| [Three, no bath](long.txt) | 0.80 | 10.08 ps | 0 | 0.000932 | 348–379 | 0.000197 | 0.00243 |

In the [first three-step Langevin trial](bath3-initial.txt) kappa 0.8 led to 196 retries by 3.024 ps. That trial used one snapshot per 1.008 ps block and was stopped. The subsequent run at 0.84 completed with 13,441 full evaluations including the initial one and averaged 3,891 inner steps/s during MD calls. The higher kappa was chosen after observing the failure and stays opt-in. Retest it on other seeds and structures. With no bath, the field-driven system heated to 379 K and the energy change reached +1.17 meV/atom at 10.08 ps. The energy change with a Langevin bath includes heat exchange. These tests do not establish long-time stability, ion transport or nucleation rates.

## Repeat the 10.08 ps checks

```bash
frame=benchmarks/cuda_water/start.extxyz
opts=(--samples 10 --interval 4032 --block 192 --spacing 0.65 --fine 0.65)
python benchmarks/validate_cuda_respa.py "$frame" "${opts[@]}" --inner 2 --langevin
python benchmarks/validate_cuda_respa.py "$frame" "${opts[@]}" --inner 3 --langevin --xl-kappa 0.84
python benchmarks/validate_cuda_respa.py "$frame" "${opts[@]}" --inner 3
```

The starting coordinates and initial velocity seed match the timing test. The equal grid spacings isolate propagation error from differences in the mesh. The 1.152 ps test above uses a finer reference grid. Results can vary across GPUs and trajectories.

## Regression tests

Use an editable CUDA build so the test suite can import the native extension from the source tree. The example targets an RTX 3080. These tests exercise the ASE and CUDA integrators, wrapped coordinates, thermostat retries, electric fields and same-frame PCG checks.

```bash
SHELLFF_CUDA_ARCH=sm_86 uv pip install -e '.[dev]' --config-setting 'build-args=--features python,rayon,cuda-skip-miri'
SHELLFF_TEST_CUDA=1 python -m pytest -q tests/test_shellff_respa.py tests/test_shellff_cuda_md.py tests/test_periodic_field.py
```
