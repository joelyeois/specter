# Manage jobs

A job is a numbered output folder that describes itself: a directory named
`J001`, `J002`, and so on, holding the output files of one run beside a
`job.json` that records every parameter of the run, the SPECTER version and
git commit that produced it, and, for a reconstruction, the loss and
resolution history. Jobs are grouped under a project, so the settings of
every past run remain available.

This page covers what the `specter simulate`, `build`, `reconstruct` and
`match` commands share: when a run is tracked, where its files are written,
what `job.json` contains, and the `specter jobs list`, `show` and `diff`
commands that inspect and compare runs. The package behind them is
[`specter.jobs`](../api/jobs.md).

## Worked example

Two particle stacks, simulated into one project from the example config:

```bash
specter simulate particles --config configs/particle.toml \
    --n_pixels 32 --n_particles 2 --device cpu --project proteasome-trial
specter simulate particles --config configs/particle.toml \
    --n_pixels 32 --n_particles 4 --defocus 8000 --device cpu \
    --project proteasome-trial
```

`--project` turns tracking on. Each run is written to
`output_dir/[project/]job_type/J00N/`, where `output_dir` is the
`"particles"` that `configs/particle.toml` sets:

```text
particles/proteasome-trial/particles/J001/{job.json,particles.mrcs,particles.star}
particles/proteasome-trial/particles/J002/{job.json,particles.mrcs,particles.star}
```

The `specter jobs` commands read those records. They take the root of the
job tree as `--base_dir`; see [Locating `--base_dir`](#locating-base_dir) for
the default:

```bash
specter jobs list --base_dir particles
specter jobs show J002 --project proteasome-trial --base_dir particles
specter jobs diff J001 J002 --project proteasome-trial --base_dir particles
```

`diff` reports the `--n_particles 4 --defocus 8000` of the second run as the
two fields that changed. The sections below describe each step.

## Which commands track runs

Tracking is optional for most commands, always on for reconstruction, and
unavailable for `specter build ice`:

| Command | Job-type folder | Tracked |
|---|---|---|
| `specter simulate particles` | `particles` | With `--project` or `--job_id` |
| `specter simulate micrograph` | `micrographs` | With `--project` or `--job_id` |
| `specter simulate tiltseries` | `tiltseries` | With `--project` or `--job_id` |
| `specter build tomogram` | `tomograms` | With `--project` or `--job_id` |
| `specter build potential` | `potentials` | With `--project` or `--job_id` |
| `specter match particles` | `match` | With `--project` or `--job_id` |
| `specter reconstruct particles` (`specter ghostbuster particles`) | `reconstructions` | Always |
| `specter reconstruct tomogram` (`specter ghostbuster tomogram`) | `tomogram_reconstructions` | Always |
| `specter refine ctf` | `ctf_refinements` | Always |
| `specter refine poses` | `pose_refinements` | Always |
| `specter build ice` | none | Never |

A run of an optional command is tracked when `project` or `job_id` is set,
and is otherwise written directly to `output_dir`. The two reconstruction
commands and the two `specter refine` commands have no untracked mode and open a job with or without `--project`.
`specter build ice` writes a replacement `IceBank` library, which is not the
output of a single run; the command has no `--project` or `--job_id` flag,
and `specter jobs` does not list its output.

## Turning tracking on

For the optional commands, either flag is sufficient:

```bash
specter simulate particles --pdb_source 6bdf --project proteasome
```

```bash
specter simulate particles --pdb_source 6bdf --job_id J001
```

`--project` names a group of related jobs and places them under a shared
folder. `--job_id` pins the job directory a run writes into, in place of the
next free number. A run given only `--job_id` is still tracked and is
written to `output_dir/<job_type>/<job_id>/`, in the default project of that
directory (see [Directory layout](#directory-layout)). Passing both places
the pinned job in the named project:
`output_dir/<project>/<job_type>/<job_id>/`.

Pinning `--job_id` also resumes a run. When the directory already holds a
`job.json`, the new invocation reads it and merges into it. Two separate
commands reconstruct the gold-standard half-sets A and B into one job in
this way; see
[Reconstruct a volume](reconstruction.md#reconstructing-halves-separately)
for the commands and
[Resuming into an existing job](#resuming-into-an-existing-job) for what is
validated.

## Directory layout

A tracked run is written to:

```
output_dir/[project/]job_type/J00N/
```

`project` is optional. Without it the project segment is absent from the
path and the run stays tracked, in the default project of `output_dir`. That
suits a directory that holds the jobs of one project. `--project` divides
one shared `output_dir`, such as a scratch directory used for several
structures, into named projects.

Numbering is one sequence per project, shared by every job type in it. A
project whose first run is a reconstruction has `J001` there, and a particle
stack simulated into the same project afterwards is `J002`.

### Resolving `output_dir`

Every config has one output-path field, `output_dir`, whose meaning depends
on whether the run is tracked:

| `output_dir` | Untracked | Tracked |
|---|---|---|
| Unset | `<job_type>/` | `$SPECTER_JOBS_DIR` when it is set; otherwise the project root, the nearest directory at or above the current one that holds a `.specter` marker |
| Set (TOML or `--output_dir`) | The directory the files are written to | The root of the `[project/]job_type/J00N/` tree |

Untracked, `output_dir` is the folder the files are written to directly.
Tracked, it is the root under which the numbered job tree is created. The
unset default differs between the two columns because the tracked layout
supplies its own `job_type` segment.

Setting `SPECTER_JOBS_DIR` collects every tracked run in one tree, whatever
directory each is launched from:

```bash
export SPECTER_JOBS_DIR=/data/specter-jobs
```

An `output_dir` given in the TOML file or as a flag takes precedence over the
variable, and an untracked run ignores it.

!!! note "The example simulation configs set `output_dir`"

    `configs/particle.toml`, `micrograph.toml`, `tiltseries.toml` and
    `tomogram.toml` set `output_dir` explicitly (`output_dir = "particles"`,
    and so on). A tracked run from one of them is rooted at that value and
    does not search for a `.specter` marker:

    ```bash
    specter simulate particles --config configs/particle.toml --project proteasome
    ```

    writes to `particles/proteasome/particles/J001/`. To root the job tree at
    the project root, remove the `output_dir` line from the config.
    `--output_dir ""` is a set value and roots the tree at the current
    directory. The matching `--base_dir` for `specter jobs` is then
    `particles`. `configs/reconstruct.toml` leaves `output_dir` unset,
    because a reconstruction is always tracked.

## The `.specter` project marker

`.specter` is an empty marker file that names the root of a project. Its
contents are never read. A tracked run whose `output_dir` and
`SPECTER_JOBS_DIR` are both unset searches
upward from the current directory for the marker, and creates it in the
current directory when none is found. At an interactive terminal the command
asks first (`Start a new project here?`); otherwise it creates the marker
and prints a notice, so that a batch job is not blocked by a prompt.

Because the search walks upward, a tracked command run from a subdirectory
of an initialised project is written into that project. Given `.specter` at
`/data/proteasome/` and a job at
`/data/proteasome/particles/J001/`, the same command run from
`/data/proteasome/analysis/` creates `J002` in the same project.

## `job.json`

Every job directory holds one `job.json`. An example, reduced to the fields
common to every job type:

```json
{
  "id": "J002",
  "type": "particles",
  "project": "proteasome-trial",
  "status": "complete",
  "created_at": "2026-08-24T20:46:33.400665+00:00",
  "specter_version": "0.1.0",
  "specter_commit": "a1b2c3d",
  "params": {
    "pdb_source": "6bdf",
    "n_particles": 4,
    "defocus": 8000,
    "scattering_model": "projection",
    "...": "every other config field, under the same names --config's TOML uses"
  }
}
```

- **`status`** is `"running"` while the job is in progress, `"complete"`
  after a clean exit, or `"failed"` when the process raised an exception,
  whose message is then recorded as `"error"`. A finished job also records
  `"completed_at"`. A `job.json` left at `"running"` after the process has
  exited belongs to a run that was killed.
- **`specter_commit`** is the short git commit of the SPECTER checkout that
  ran, whatever directory the command was launched from. `-dirty` is appended
  when the package's source had uncommitted changes. It is `"unknown"` when
  SPECTER was not installed from a checkout.
- **`params`** holds every config field of the run. A job recorded before
  `Ghostbuster` took its inputs as `cs_path`, `images_path` and `dose`
  spells those three `cs_file`, `mrc_file` and `dose_per_angstrom`, so
  `specter jobs diff` against such a job lists them as differences. A
  reconstruction also logs its results, such as the loss
  history and the per-epoch resolutions; see
  [Reconstruct a volume](reconstruction.md#outputs). A value that JSON
  cannot hold is converted: a 0-dimensional tensor becomes a number, a
  larger tensor becomes a `{"shape": ..., "dtype": ...}` summary, and any
  other object becomes a truncated `repr()`.

`specter jobs diff` compares `params`, and `specter jobs list --show` reads
from it. The table columns of `specter jobs list` come from `id`, `type`,
`project`, `status` and `created_at`.

### Resuming into an existing job

A run given a `--job_id` whose directory already holds a `job.json` resumes
into it. Incoming parameters are merged into the recorded ones, and a key
present in both takes the new value. The parameters a reconstruction was
constructed with are checked more strictly: each must equal the stored
value, and a `ValueError` names every key that does not, with both values.
A `--halfset B` call that shares a `--job_id` with an earlier `--halfset A`
call must therefore use the same particle file, dose, scattering model and
other settings, and differ only in the half it reconstructs. An error in the
second command is reported and cannot produce an inconsistent pair of
half-maps.

Only the keys the resuming call supplies are checked. A key that an earlier
call logged after construction, such as a result, is left unchanged.

## `specter jobs list`

Lists every job under a base directory, one row per job, ordered by project,
job type and job number:

```bash
specter jobs list --base_dir particles --project proteasome-trial
```

```text
┏━━━━━━━━━━━━━━━━━━┳━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Project          ┃ ID   ┃ Type      ┃ Status   ┃ Created          ┃ Params                                                      ┃
┡━━━━━━━━━━━━━━━━━━╇━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┩
│ proteasome-trial │ J001 │ particles │ complete │ 2026-08-24 20:44 │ pdb_source=6bdf  assembly=True  n_pixels=32  pixel_size=1.0 │
│ proteasome-trial │ J002 │ particles │ complete │ 2026-08-24 20:44 │ pdb_source=6bdf  assembly=True  n_pixels=32  pixel_size=1.0 │
└──────────────────┴──────┴───────────┴──────────┴──────────────────┴─────────────────────────────────────────────────────────────┘
```

`Status` is colour-coded (green `complete`, yellow `running`, red `failed`)
in a terminal that supports colour. Without `--project` the command lists
the jobs of every project under `--base_dir`.

### Locating `--base_dir`

The root of the job tree is `--base_dir`, else `SPECTER_JOBS_DIR`, else the
nearest directory at or above the current one that holds a `.specter` marker.
The last two are the defaults of a tracked run with no `output_dir`, so
`specter jobs list` finds such runs without a flag. From Python,
`jobs.base_directory(...)` sets the root. When none of the three applies, the
command stops with:

```text
No job directory given. Pass --base_dir with the directory a run wrote its
jobs to (for example --base_dir particles), set SPECTER_JOBS_DIR, or run
inside a project with a .specter marker.
```

The value is whatever `output_dir` resolved to for the runs to inspect (see
[Resolving `output_dir`](#resolving-output_dir)): the root of the job tree,
which is neither a job directory nor necessarily the project root.

### Choosing the columns

The `Params` column shows the first four scalar parameters in the order
they were logged, with a path shortened to its file name. When a listed job
is a gold-standard reconstruction, a `Resolution` column shows its resolution
and how it was measured: `corrected` for the mask-corrected value when one was
recorded, else `masked`, else `unmasked`. `--show` replaces both with one
column for each key named:

```bash
specter jobs list --base_dir particles --show n_particles,defocus
```

```text
┏━━━━━━━━━━━━━━━━━━┳━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━┓
┃ Project          ┃ ID   ┃ Type      ┃ Status   ┃ Created          ┃ n_particles ┃ defocus           ┃
┡━━━━━━━━━━━━━━━━━━╇━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━┩
│ proteasome-trial │ J001 │ particles │ complete │ 2026-08-24 20:44 │ 2           │ [5000.0, 15000.0] │
│ proteasome-trial │ J002 │ particles │ complete │ 2026-08-24 20:44 │ 4           │ 8000              │
└──────────────────┴──────┴───────────┴──────────┴──────────────────┴─────────────┴───────────────────┘
```

A dot reaches inside a nested value, as in `--show mask_check.too_tight`. A
key that is missing from a job's `params`, such as a key of another job type,
is printed as `-`. Passing every field of interest
(`--show resolution_gold_standard,lr,epochs`) compares many runs in one
table.

## `specter jobs show`

Prints the complete `job.json` of one job:

```bash
specter jobs show J002 --project proteasome-trial --base_dir particles
```

```json
{
  "id": "J002",
  "type": "particles",
  "project": "proteasome-trial",
  "status": "complete",
  "created_at": "2026-08-24T20:46:33.400665+00:00",
  "specter_version": "0.1.0",
  "specter_commit": "unknown",
  "params": {
    "pdb_source": "6bdf",
    "assembly": true,
    "n_pixels": 32,
    "n_particles": 4,
    "defocus": 8000,
    "scattering_model": "projection",
    "...": "..."
  }
}
```

`show` takes one job id. To compare the parameters of several jobs, use
[`specter jobs list --show`](#specter-jobs-list); to compare two jobs field
by field, use `specter jobs diff`.

A job id that does not exist under the given project and base directory
fails with the message that `diff` shares:

```text
No job 'J999' found under particles/proteasome-trial (searched every job-type subfolder)
```

## `specter jobs diff`

Compares the `params` of two jobs and prints the keys that differ:

```bash
specter jobs diff J001 J002 --project proteasome-trial --base_dir particles
```

```text
┏━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━┳━━━━━━┓
┃ Key         ┃ J001              ┃ J002 ┃
┡━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━╇━━━━━━┩
│ defocus     │ [5000.0, 15000.0] │ 8000 │
│ n_particles │ 2                 │ 4    │
└─────────────┴───────────────────┴──────┘
```

A value inside a nested one is compared on its own and has a dotted key, such
as `mask_check.too_tight`. The progress log of a reconstruction (per-epoch
losses and resolutions, solver iterations) differs between any two runs, so
its entries are counted below the table, and values longer than 100
characters are cut. `--all` prints both in full.

Keys on which both jobs agree are omitted. A key present in the `params` of
one job and absent from the other is shown with `None` on the missing side.
Two jobs with identical parameters print `Jobs are identical.`

## See also

- [Reconstruct a volume](reconstruction.md): the gold-standard workflow,
  resuming two half-sets into one job, and what a reconstruction logs.
- [Configure a run](configuration.md): how the TOML file and the flags
  produce the values recorded in `params`.
- [Match an experimental dataset](dataset-twin.md): tracking a full-dataset
  run with `--project`.
- [`specter.jobs`](../api/jobs.md): the Python API (`Job`, `JobDatabase`,
  `base_directory`) behind the commands on this page.
