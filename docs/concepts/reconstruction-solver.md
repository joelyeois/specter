# The converged solve

A gold-standard reconstruction (`specter reconstruct particles`, with the
default `--solver converged`) has two stages. The first fits each half-set
with Adam on mini-batches. The second solves each half to the minimum of a
regularised loss by conjugate gradients, starting from the Adam map. This
page gives the objective of the second stage, the mask its prior is measured
in, and the way both stages bound their device memory.
[Reconstruct a volume](../user-guide/reconstruction.md) describes the command
and its outputs.

## Objective

Adam on mini-batches stops at a level set by its learning rate and batch
size, and a map fitted without a prior over-fits the frequencies the data do
not determine. The second stage therefore minimises the image loss plus a
Wiener prior:

$$
\frac{1}{2}\sum_i \lVert y_i - p_i(V) \rVert^2
+ \frac{1}{2}\sum_k \lambda(k)\,\lvert \hat V(k) \rvert^2,
\qquad
\lambda(k) = \frac{\bar W(k)}{\mathrm{SSNR}(k)},
$$

where $y_i$ is image $i$, $p_i$ the forward model's prediction of it,
$\hat V$ the Fourier transform of the map $V$, $\bar W(k)$ the curvature of
the data term averaged over a Fourier shell, and
$\mathrm{SSNR}(k) = \mathrm{FSC}(k) / (1 - \mathrm{FSC}(k))$ the
signal-to-noise ratio of one half-map. The FSC is that of the two Adam
half-maps inside the mask described below, averaged over five shells and
made non-increasing with resolution. Where the FSC is near zero, its
shell-to-shell noise would otherwise change $\lambda$ by an order of
magnitude between neighbouring shells. This is the prior of Scheres (2012).

The minimiser of the regularised loss is a Wiener-filtered map, written as
`volume_A_filtered.mrc` and `volume_B_filtered.mrc`. Multiplying it by
$1 + 1/\mathrm{SSNR}(k)$ undoes the filter and gives the unfiltered half-map
(`volume_A.mrc`, `volume_B.mrc`), which is what an FSC and later sharpening
expect.

## The mask

The FSC is measured inside `--fsc_mask` when that map is on the
reconstruction's grid. A mask on any other grid is not used, with a warning,
outside `--test_run`. Otherwise the mask is derived from the half-maps and
written to `mask_auto.mrc`.

The derived mask encloses the region where the two halves share signal near
their resolution. Both half-maps are band-passed between $2r$ and $r$, where
$r$ is their FSC = 0.143 resolution inside a soft sphere, and multiplied.
The product is smoothed over $3r$, so that noise, which is independent
between the halves, averages out, and thresholded at half its maximum.
Density that is present at low resolution but disordered at high
resolution, such as the packaged genome of a capsid, is excluded, so the
SSNR is that of the ordered structure.

The edge of the mask and its tightening follow the published description of
CryoSPARC's
[resolution mask](https://guide.cryosparc.com/processing-data/tutorials-and-case-studies/tutorial-dynamic-masking-in-refinements-v5.0).
The mask is 1 within $2r$ of the region and falls along a cosine to 0 at
$5r$. The length $r$ starts at the soft-sphere FSC = 0.143 resolution and
decreases in steps of 0.125 Å. The mask kept is the tightest whose FSC
crosses 0.143 within two Fourier shells of its noise-substituted FSC (Chen
et al. 2013), which is the FSC of the halves with their phases randomised
beyond FSC = 0.8 and measures the correlation a mask introduces by itself.
On CryoSPARC's half-maps of EMPIAR-13202, 10551 and 12391, the SSNR measured
in this mask is 0.89 to 1.10 times the SSNR measured in the mask CryoSPARC
wrote.

## Minimisation

Each half is minimised by preconditioned nonlinear conjugate gradients from
its Adam map. Every iteration sums the gradient over all of the half's
particles. The step length comes from that gradient's slope along the search
direction and the loss's curvature along it, measured on a random 5% of
particles, and the preconditioner is $1 / (\bar W(k) + \lambda(k))$.
Symmetry enters as part of the model: the solver varies a map $U$ and
predicts the images of its point-group average $S(U)$. It therefore does not
assume that averaging an averaged map leaves it unchanged, which for I1
holds only inside the inscribed sphere.

`--solver_iterations` (default 4) sets the number of iterations, each of
which costs about one Adam epoch. On EMPIAR-13202 at 100 kV (125,000
particles per half, a 300-voxel box), four iterations from five Adam epochs
reached the same map as sixteen iterations, to
$1 - \mathrm{FSC} \le 3 \times 10^{-6}$ in every band.

On several devices the solve is data-parallel. Every quantity an iteration
takes from the particles (the gradient, the loss, the curvature probes and
the line search's loss changes) is a sum over them. Each device sums a
contiguous share of the particles against its own copy of the map, and the
shares are summed across the devices before the conjugate-gradient update,
which every device then takes identically. The map and each search direction
are copied from the first device to the others before the particles see
them, so the devices cannot drift apart by rounding. The result equals the
single-device solve up to the order of the summation.

## Memory of the solve

`--solver_batchsize` sets how many particles pass through the forward model
at once, on each device. It changes speed and device memory and leaves the
solution unchanged, since every iteration sums over all particles. An
integer fixes the batch. The default, `auto`, predicts the largest batch
that fits before the solve begins:

1. One gradient pass and the line search's two passes are run on a single
   batch, while as many map-sized arrays are held as an iteration holds, and
   the peak device memory is measured.
2. Probes at one and two particles give a first estimate, and a third probe
   is run at a quarter of that estimate.
3. The line $m(b) = m_0 + m_1 b$ through the peaks at two particles and at
   the third probe is solved for the largest batch $b$ with
   $m(b) \le 0.85\,F$, where $F$ is the free device memory. Memory does not
   grow linearly from the first particle to the second, so the line is drawn
   through the larger batches.

Every pass is split into batches equal to within one particle, since a short
last batch fragments PyTorch's memory cache and raises the peak above what
the probe measured. The peak is read from the driver for this process
(NVML), because cuFINUFFT (Shih et al. 2021), which evaluates the
anisotropic-magnification warp, the exact rotation and the exact point-group
average, allocates outside PyTorch, where PyTorch's own memory statistics do
not see it. The prediction is made in advance because an allocation that
fails inside cuFINUFFT leaves the CUDA context unusable, so the batch cannot
be found by halving it after an out-of-memory error. Halving remains as a
fallback for errors raised by PyTorch's allocator, from which it can
recover. The batch reached and the fitted line are recorded in `job.json`.

## Memory of one optimisation step

In the Adam stage, `--batchsize` is the global batch. The particle order is
drawn once per epoch, as a single device draws it, and each batch is divided
among the devices in contiguous shares that differ in size by at most one
particle, so a short last batch can leave a device no particles. Each device
weights its loss, a mean over its share, by the share's fraction of the
batch, and the gradients are summed across the devices before the optimiser
steps. The sum is the gradient of the whole batch's mean loss. Under
`16-mixed` precision, the loss scaler's overflow check runs on the summed
gradient, which is the same on every device, so all devices skip or take a
step together. A device whose process ends early stops the run with an error
naming the device; the other devices would otherwise wait for it until the
group's 60-minute communication timeout.

`--micro_batchsize` bounds the device memory of one step without changing
the step. Each batch is passed through the forward model and backpropagated
that many particles at a time, every chunk's loss weighted by its share of
the batch, and the optimisers step once on the accumulated gradient. The
loss is a mean over particles, so the update equals that of the whole batch
in one pass, to floating-point rounding. Under several GPUs each device
accumulates its share of the batch in this way, and the gradients are summed
across the devices once, after the last chunk.

A multislice gradient at a 300-pixel box needs about 2 GB of device memory
per particle, so a batch of 256 does not fit in one pass. The default,
`auto`, predicts the chunk on each device from the measured peak device
memory of small chunks on the first step, in the way `--solver_batchsize`
does, and halves it if PyTorch then runs out of memory, repeating that step.
Over many steps PyTorch's cache of freed memory can grow to about 1.4 times
the peak of a single step, which would leave no room for cuFINUFFT's own
allocations. `auto` therefore takes the largest chunk whose peak, grown by
that factor, still fits the free memory, and the cache is not emptied
between steps. At a 300-pixel box on an L40, this was faster than emptying
the cache before every step with the largest chunk that fits once: a step
took 1.10 to 1.14 times less time under `multislice` (11 particles a chunk
against 17) and 1.18 to 1.29 times less under trilinear `rytov` (74 against
113 or 86), with a peak 7 to 13 GiB lower. The cache is emptied before each
step only when not even one particle leaves room for the growth. On the CPU
the chunk is the whole batch. An integer fixes the chunk.

## Limitations

The solve holds poses, shifts and defocus fixed, and runs only for
`--halfset gold`, since its prior needs both halves. The prior depends on
the mask the FSC is measured in; see
[Limitations](../user-guide/reconstruction.md#limitations) of the
reconstruction guide.

## References

- Chen, S., McMullan, G., Faruqi, A. R., Murshudov, G. N., Short, J. M.,
  Scheres, S. H. W., & Henderson, R. (2013). High-resolution noise
  substitution to measure overfitting and validate resolution in 3D structure
  determination by single particle electron cryomicroscopy.
  *Ultramicroscopy*, 135, 24–35.
  [doi:10.1016/j.ultramic.2013.06.004](https://doi.org/10.1016/j.ultramic.2013.06.004)
- Scheres, S. H. W. (2012). RELION: Implementation of a Bayesian approach
  to cryo-EM structure determination. *Journal of Structural Biology*,
  180(3), 519–530.
  [doi:10.1016/j.jsb.2012.09.006](https://doi.org/10.1016/j.jsb.2012.09.006)
- Shih, Y.-h., Wright, G., Andén, J., Blaschke, J., & Barnett, A. H. (2021).
  cuFINUFFT: A load-balanced GPU library for general-purpose nonuniform FFTs.
  In *2021 IEEE International Parallel and Distributed Processing Symposium
  Workshops (IPDPSW)* (pp. 688–697). IEEE.
  [doi:10.1109/IPDPSW52791.2021.00105](https://doi.org/10.1109/IPDPSW52791.2021.00105)
