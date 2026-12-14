# Forward simulation

Once a [specimen](specimens.md) volume \(V(x,y,z)\) exists, the physics
that turns it into a simulated image is the same whether \(V\) came from
the single-particle or the cryo-ET path. Every simulation, whether a
particle `Specimen`, a micrograph's `Sample` or a `TiltSeries`, runs the
same three stages:

1. **[Scattering](scattering/index.md)**: propagate the electron wave
   through \(V\) (multislice, Rytov, first Born, or projection) to obtain
   an exit wave. Absorption enters here as the imaginary part of the
   potential: by default it is the real potential scaled by the
   amplitude-contrast ratio, and under `absorption_model="inelastic_mfp"`
   it is derived per material from measured inelastic mean free paths.
2. **[Aberrations](aberrations.md)**: apply the microscope's transfer
   function (defocus, spherical aberration, astigmatism, and the
   associated envelopes) to the exit wave, through `ExitWave.apply_ctf`.
   The stage is optional: `ExitWave.intensity` can be called on an exit
   wave directly.
3. **[Detector](detector.md)**: form the intensity (`ExitWave.intensity`)
   and record it (`Image.detect`), modelling the physical detector's MTF,
   noise, and (for direct electron detectors) coincidence loss.

A `TiltSeries` runs the same chain once per tilt angle instead of once per
particle, with the same per-image physics and a different pose and
accumulated dose for each tilt.

!!! example "In code"
    This page is the theory behind [the walkthrough](../walkthrough/index.md), which shows it step by step with code and figures.

!!! info "Source"
    `specter.imaging` holds the objects; each stage is a plain function in
    `specter.imaging._stages` or an engine module (`Scattering`,
    `Aberration`, `Detector`) that every object calls.

## References

- Yeo, J., & Loh, N. D. (2026). Pursuing the physics of cryo-EM image
  formation. In *Current approaches to cryo-electron microscopy* (Progress
  in Molecular Biology and Translational Science, pp. 41–69). Elsevier.
  [doi:10.1016/bs.pmbts.2026.05.001](https://doi.org/10.1016/bs.pmbts.2026.05.001)
