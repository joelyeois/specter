# Detector

The final stage of [forward simulation](forward-simulation.md) converts
the aberrated exit wave into a detector image: intensity formation, MTF
blur, zero-frequency counting efficiency, Poisson shot noise, and, for
direct electron detectors, coincidence loss.

!!! example "In code"
    This page is the theory behind [Detection](../walkthrough/detection.md), which shows it step by step with code and figures.

!!! info "Source"
    `specter.detectors.Detector` (image formation, MTF, coincidence
    loss) and `specter.detectors` (bundled MTF/DQE curves per detector
    model). Figures are produced by `docs-figures/detector.py`, which
    calls both directly.

## Intensity formation

`Detector.image` converts the aberrated exit wave to an expected electron
count per pixel, with a model-dependent formula:

\[
\text{nonlinear:}\quad I = D\cdot p^2\cdot d_0 \cdot |\psi|^2,
\qquad
\text{linear:}\quad I = D\cdot p^2\cdot d_0 \cdot (\psi + 1)
\]

where \(D\) is dose (e⁻/Å²), \(p\) is pixel size, and \(d_0\) is
`dqe0` (below). The nonlinear model takes the squared magnitude of a
complex exit wave. The linear model adds the real-valued, CTF-filtered
projected potential to a unit background, the weak-phase-object convention
of `Scattering.ctf` and `aberration_model="linear"`.

An image may be resampled under anisotropic magnification before the MTF is
applied. `Image.detect(anisomag=...)` takes one 2×2 matrix per image, and
`Detector.anisomagnify` evaluates the image at the warped positions from its
Fourier coefficients with a non-uniform FFT, which is exact for a
band-limited image and involves no real-space interpolation.

## Modulation transfer function { #mtf-a-pure-blur }

Every bundled detector MTF (`specter.detectors`) is normalized so that
\(\mathrm{MTF}(0) = 1\). The Fourier-space multiplication in
`Detector.add_mtf` therefore redistributes signal between pixels and
conserves the mean count.

![MTF vs. spatial frequency for every bundled detector model.](../assets/images/detector-mtf-overlay.png){ width="600" }
///caption
MTF vs. spatial frequency for every bundled detector model.
///

The K3 curves come from [Gatan](https://www.gatan.com/)'s
published MTF datasheets. The K2 Summit curve (`k2_300kv`, counting mode at
300 kV) is Gatan's published MTF table on the same frequency grid as the K3
tables, evaluated at the K2's 5 µm physical pixel; supply super-resolution
data binned back to physical pixels. It falls to 0.86 at half Nyquist and
0.61 at Nyquist. The Falcon 4i (a
[Thermo Fisher Scientific](https://www.thermofisher.com/) detector) curves
are derived instead from three published DQE points (0,
0.5, and 1x Nyquist; Thermo Fisher Scientific 2022) under the white-noise
approximation \(\mathrm{DQE}(k) \approx \mathrm{MTF}(k)^2\) (McMullan et
al. 2009). The shape is recovered as
\(\mathrm{MTF}(k) = \sqrt{\mathrm{DQE}(k)/\mathrm{DQE}(0)}\), which is one
at zero frequency, with quadratic interpolation between the three points. The Falcon 3EC
(`falcon3ec_300kv`, High Quality electron-counting mode at 300 kV) uses the same
conversion on a full DQE curve rather than three points: the curve measured by
McMullan and Henderson and published in Thermo Fisher's Falcon 3EC datasheet
(Thermo Fisher Scientific 2018), digitised onto the K3 frequency grid. It
falls steeply over the last fifth of the Nyquist range, which three points would not capture. `"perfect"`
is the ideal pixel-integration limit, \(\mathrm{sinc}(\pi k / 2 k_{Nyq})\),
limited only by the finite pixel aperture (McMullan et al. 2009).

### Images resampled after recording

An MTF is a property of the detector's physical pixel. A particle stack that
was Fourier-cropped or binned from its micrographs has a coarser pixel, and its
Nyquist frequency reaches only part of the detector's. Evaluating the MTF on
the image pixel would stretch the whole curve over the resampled range and
place the detector's Nyquist fall-off at the image's Nyquist. `detector_pixel_size`
(Angstrom) names the pixel the movies were recorded at; the curve is then
evaluated on that pixel and read off at the image's frequencies. For a stack
recorded at 0.514 Å and cropped to 0.703 Å, the image's Nyquist is 0.73 of the
detector's, where the Falcon 3EC MTF is 0.84 rather than the 0.59 it has at the
detector's Nyquist. `specter match particles` reads the recording pixel from the
particle metadata (`location/micrograph_psize_A` in a CryoSPARC `.cs` file,
`rlnMicrographOriginalPixelSize` in a RELION `.star` file) and sets it when it
differs from the particles'. Left unset, the image pixel is taken as the
physical pixel.

## Counting efficiency DQE(0) { #dqe0-a-separate-counting-efficiency }

\(\mathrm{DQE}(0)\), the fraction of incident electrons that a detector
registers, is a physical effect distinct from the blur of the MTF and is
modelled separately: `Detector.image` scales the expected electron count by
`dqe0` and leaves the MTF unchanged. Thinning a Poisson arrival process by a
fixed probability leaves a Poisson process with the scaled mean, so the
scaling reproduces both the reduced signal and the reduced shot noise; folding
\(\mathrm{DQE}(0)\) into the MTF instead would scale counts by
\(\sqrt{\mathrm{DQE}(0)}\) and give the wrong noise statistics.

![DQE(0) per detector model.](../assets/images/detector-dqe0-bar.png){ width="500" }
///caption
DQE(0) per detector model.
///

Falcon 4i, Falcon 3EC and K2 have published low-dose-rate values
(0.92, 0.95 and 0.80 at 300 kV; Thermo Fisher Scientific 2022, 2018;
McMullan et al. 2014). K3's datasheet (Gatan, Inc. 2021) gives only lower bounds on its DQE
(above 0.90 at its peak at 300 kV) at no stated dose rate, which is not a
low-dose-rate DQE(0), so the K3 defaults to 1.0, an ideal counter. `dqe0`
must be a low-dose-rate value: published DQE falls with dose rate largely
because of coincidence loss (Li, Zheng et al. 2013; McMullan et al. 2014),
which is modelled separately (below), and a high-flux figure would count
that loss twice.

## Coincidence loss

Direct electron detectors lose counts when two electrons arrive close
enough together, within one readout frame, that the detector cannot
resolve them as separate events. `Detector.apply_coincidence` models this
with a randomized square-cell exclusion grid (`apply_detector_physics`):
it Poisson-samples electrons per pixel from the (already MTF-blurred,
dose-scaled) intensity map, jitters them to continuous sub-pixel
positions, assigns them to grid cells sized so cell area equals the
exclusion disc area \(\pi r^2\), and keeps only the first electron
landing in each cell per frame. The model is locally bounded: exclusion
does not chain by transitivity across a frame as it would in a
connected-component pairwise model. Its fitted effective
exclusion area matches an exact pairwise disc calculation to within
0.4%.

![Left: detected/incident electron ratio vs. incident dose, at the Falcon 4i-calibrated coincidence radius. Right: radially averaged noise power spectrum with and without coincidence loss, at a fixed dose, both normalized to their own high-frequency plateau.](../assets/images/detector-coincidence-loss.png){ width="900" style="display:block;margin:1.2em auto;" }
///caption
Left: detected/incident electron ratio vs. incident dose, at the Falcon 4i-calibrated coincidence radius. Right: radially averaged noise power spectrum with and without coincidence loss, at a fixed dose, both normalized to their own high-frequency plateau.
///

The figure shows two consequences of the mechanism. On the left, the
detected fraction falls with incident dose rate, because more electrons
arriving in one frame leave more of them in an occupied cell. The exclusion
radius of the Falcon 4i at 300 kV is calibrated at 2.0 physical pixels
against beam-only micrographs spanning 0.15-31.29 e⁻/px/s. The value is
obtained from the noise power spectrum alone: for flat illumination the
low-frequency noise power divided by the mean count equals
\(1 - \pi r^2 m\), with \(m\) the counts per pixel per frame, which gives
2.0 px without reference to the reported dose. With the counting efficiency
DQE(0) = 0.92 modelled explicitly, the same radius reproduces the measured
detected-electron yield to ~3% RMSE. The K2 Summit's 2.54 physical
pixels is obtained by inverting the same model against Campbell et al.
(2015)'s measurement of a 25% loss at ~12 e⁻/px/s and 400 frames per second
(Li, Mooney et al. 2013).
Both values are listed in `detectors.EXCLUSION_RADIUS_PX`; a radius belongs
to the camera unit and its counting configuration, and serves as a prior
for other cameras of the same model. On the right, exclusion lowers the
noise power at low spatial frequency relative to Poisson noise: each
detected electron excludes its neighbourhood for one frame, which suppresses
variance at scales larger than the exclusion radius and leaves the
per-pixel noise floor at high frequency nearly unchanged. Measurements on
direct electron detectors show the same feature (Li, Zheng et al. 2013;
McMullan et al. 2014). Zambon (2024) gives a closed-form treatment of
coincidence loss at the level of per-pixel statistics (Roach's
statistical-overlap model), which describes its effect on DQE but not the
spatially correlated low-frequency dip shown above;
`Detector.apply_coincidence` does not use it.

### From a detector radius to a simulation radius

The calibrated radius and the `coincidence_radius` setting are in different
units. `EXCLUSION_RADIUS_PX` is in physical detector pixels and applies per
hardware frame, the interval over which the camera counts.
`detectors.HARDWARE_FRAME_RATE_HZ` holds 320 Hz for the Falcon 4i (Thermo
Fisher Scientific 2022), 400 Hz for the K2 (Li, Mooney et al. 2013) and
1500 Hz for the K3 (Gatan, Inc. 2021; Sheng et al. 2022).
`coincidence_radius` is in pixels of the simulated image and applies per simulated frame, of which there are `n_frames`. A
simulation usually runs at a coarser pixel and with far fewer frames than the
camera recorded, so the radius is converted at constant occupancy, the mean
number of electrons per exclusion cell per frame, on which the mean loss
depends alone:

\[
\nu = \frac{\dot D_\text{px}}{f_\text{hw}}\,\pi r_\text{det}^2,
\qquad
r_\text{sim} = \sqrt{\frac{\nu}{\pi\, D\, p^2 / n_\text{frames}}},
\]

with \(\nu\) the occupancy, \(r_\text{det}\) the calibrated radius in
physical pixels, \(\dot D_\text{px}\) the dose rate in e⁻ per physical pixel per second,
\(f_\text{hw}\) the hardware frame rate, \(D\) the image dose in e⁻/Å² and
\(p\) the simulated pixel size (`detectors.coincidence_occupancy` and
`detectors.coincidence_radius_for_simulation`). A Falcon 4i at 4 e⁻/px/s gives
\(\nu = 4/320 \cdot \pi \cdot 2.0^2 = 0.157\); simulated at 1 Å,
40 e⁻/Å² and 40 frames, that is 1 e⁻ per pixel per frame and
\(r_\text{sim} = 0.22\) px. A K3 recording in correlated double sampling (CDS)
mode reads each frame twice and counts at 750 Hz rather than 1500 Hz (Sheng et
al. 2022). For such data \(f_\text{hw}\) is 750 Hz, which at the same dose
rate doubles \(\nu\) and raises \(r_\text{sim}\) by \(\sqrt{2}\).
The conversion preserves the mean loss and its
dependence on contrast, but not the spatial extent of the exclusion, which
only a detector stage run at the physical pixel and frame rate would
reproduce.

`n_frames` controls dose fractionation: it splits the total dose across
`n_frames` independent applications of the coincidence model rather than
one large-dose frame, matching how a real detector reads out multiple
frames per exposure. When `dose_weights_path` (on `Camera`) supplies a
motion-correction job's per-frame exposure-filter weights, their frame count
takes precedence over `n_frames`, since it records the fractionation the
weights were computed for; a mismatch is reported with a warning.

## References

- Campbell, M. G., Veesler, D., Cheng, A., Potter, C. S., & Carragher, B.
  (2015). 2.8 Å resolution reconstruction of the *Thermoplasma acidophilum*
  20S proteasome using cryo-electron microscopy. *eLife*, 4, e06380.
  [doi:10.7554/eLife.06380](https://doi.org/10.7554/eLife.06380)
- Gatan, Inc. (2021). *K3 Direct Detection Cameras, Models 1025 and 1024*
  (Datasheet DS-1025-FL8-CA-FEB21).
  [gatan.com](https://www.gatan.com/products/tem-imaging-spectroscopy/k3-camera)
- Li, X., Mooney, P., Zheng, S., Booth, C. R., Braunfeld, M. B., Gubbens, S.,
  Agard, D. A., & Cheng, Y. (2013). Electron counting and beam-induced motion
  correction enable near-atomic-resolution single-particle cryo-EM. *Nature
  Methods*, 10(6), 584–590.
  [doi:10.1038/nmeth.2472](https://doi.org/10.1038/nmeth.2472)
- Li, X., Zheng, S. Q., Egami, K., Agard, D. A., & Cheng, Y. (2013).
  Influence of electron dose rate on electron counting images recorded with
  the K2 camera. *Journal of Structural Biology*, 184(2), 251–260.
  [doi:10.1016/j.jsb.2013.08.005](https://doi.org/10.1016/j.jsb.2013.08.005)
- McMullan, G., Chen, S., Henderson, R., & Faruqi, A. R. (2009). Detective
  quantum efficiency of electron area detectors in electron microscopy.
  *Ultramicroscopy*, 109(9), 1126–1143.
  [doi:10.1016/j.ultramic.2009.04.002](https://doi.org/10.1016/j.ultramic.2009.04.002)
- McMullan, G., Faruqi, A. R., Clare, D., & Henderson, R. (2014). Comparison
  of optimal performance at 300 keV of three direct electron detectors for
  use in low dose electron microscopy. *Ultramicroscopy*, 147, 156–163.
  [doi:10.1016/j.ultramic.2014.08.002](https://doi.org/10.1016/j.ultramic.2014.08.002)
- Sheng, Y., Harrison, P. J., Vogirala, V., Yang, Z., Strain-Damerell, C.,
  Frosio, T., Himes, B. A., Siebert, C. A., Zhang, P., & Clare, D. K. (2022).
  Application of super-resolution and correlative double sampling in
  cryo-electron microscopy. *Faraday Discussions*, 240, 261–276.
  [doi:10.1039/D2FD00049K](https://doi.org/10.1039/D2FD00049K)
- Thermo Fisher Scientific. (2018). *Falcon 3EC Direct Electron Detector*
  (Datasheet DS0236-EN-10-2018).
  [documents.thermofisher.com](https://documents.thermofisher.com/TFS-Assets/MSD/Technical-Notes/Falcon-3EC-Datasheet.pdf)
- Thermo Fisher Scientific. (2022). *Falcon 4i Direct Electron Detector*
  (Datasheet DS0371-EN-01-2022).
  [documents.thermofisher.com](https://documents.thermofisher.com/TFS-Assets/MSD/Datasheets/falcon-detector-datasheet-ds0371.pdf)
- Yeo, J., & Loh, N. D. (2026). Pursuing the physics of cryo-EM image
  formation. In *Current approaches to cryo-electron microscopy* (Progress in
  Molecular Biology and Translational Science, pp. 41–69). Elsevier.
  [doi:10.1016/bs.pmbts.2026.05.001](https://doi.org/10.1016/bs.pmbts.2026.05.001)
- Zambon, P. (2024). Modeling the impact of coincidence loss on count rate
  statistics and noise performance in counting detectors for imaging
  applications. *Frontiers in Physics*, 12, 1408430.
  [doi:10.3389/fphy.2024.1408430](https://doi.org/10.3389/fphy.2024.1408430)
