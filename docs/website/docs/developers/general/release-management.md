---
icon: octicons/package-16
---

# Release management

## :octicons-book-16: Overview

Releases are the process by which we build and deliver software to our users.
We use a mix of automation and operational practices as part of our continuous
delivery (CD) efforts.

Releases have the following goals (among others):

* Produce and publish easily installable packages to common package managers
  for users.
* Introduce checkpoints with predictable versions around which release notes,
  testing efforts, and other related activities can align.
* Improve project and ecosystem velocity and stability.

### :octicons-calendar-16: Stable and nightly releases

In addition to stable releases, we build and publish nightly releases too.
Nightly releases are less tested and may not include all configurations at all
times, but they are convenient to install as a preview for what the next stable
release will contain.

![IREE Architecture](../../assets/images/releases_source_to_stable_dark.svg#gh-dark-mode-only)
![IREE Architecture](../../assets/images/releases_source_to_stable.svg#gh-light-mode-only)

* Stable releases are published to GitHub releases, are pushed to PyPI, and are
installable via `pip install` using default options.
* Nightly releases are published to only GitHub releases as "pre-releases" and
are installable via `pip install` using non-default options like
[`--find-links`](https://pip.pypa.io/en/stable/cli/pip_install/#finding-packages)
and our hosted index page at <https://iree.dev/pip-release-links.html>.

### :material-graph-outline: Projects in scope

The IREE release process currently considers packages in these projects to be
in scope:

* [iree-org/iree](https://github.com/iree-org/iree)
* [iree-org/iree-turbine](https://github.com/iree-org/iree-turbine)
* [nod-ai/amd-shark-ai](https://github.com/nod-ai/amd-shark-ai)

!!! info

    If you maintain a project that you would like to connect with this release
    process, please reach out on one of our
    [communication channels](../../index.md#communication-channels). The current
    project list is driven by the priorities of the project's maintainers and
    TSC, and
    we would be happy to adapt the process to include other projects too.

The dependency graph looks like this:

```mermaid
graph TD
  accTitle: Dependency graph between in-scope packages

  subgraph iree["iree-org/iree"]
    iree-base-compiler
    iree-base-runtime
    iree-base-core
    iree-tools-tf
    iree-tools-tflite
  end

  subgraph turbine["iree-org/iree-turbine"]
    iree-turbine
  end

  subgraph sharkai["nod-ai/shark-ai"]
    sharktuner
    sharktank
    shortfin
    shark-ai
  end

  iree-base-core --> iree-base-compiler
  iree-base-compiler --> sharktank
  iree-base-compiler --> iree-turbine
  iree-base-runtime --> iree-turbine
  iree-turbine --> sharktank
  iree-base-compiler --> sharktuner
  iree-base-runtime --> sharktuner
  iree-turbine --> sharktuner
  iree-base-runtime -. source dependency .-> shortfin
  sharktuner --> shark-ai
  sharktank --> shark-ai
  shortfin --> shark-ai
```

#### :fontawesome-solid-circle-nodes: Types of dependency links

`iree-base-compiler` requires a compatible version of `iree-base-core`. The
compiler wheel takes its minimum core version from `core/python/version_local.json`
when present, falling back to `core/python/version.json`. For example,
`iree-base-core~=3.15.0` allows later patches in the 3.15 series.

Most dependencies are loose requirements, not imposing strict limitations on
the versions installed. This allows users to freely install similar versions of
each package without risking issues during pip dependency resolution. This is
important for libraries near the root or middle of a dependency graph.

```text title="iree-turbine METADATA snippet" hl_lines="2-3"
Requires-Dist: numpy
Requires-Dist: iree-base-compiler
Requires-Dist: iree-base-runtime
Requires-Dist: Jinja2>=3.1.3
Requires-Dist: ml_dtypes>=0.5.0
```

The shark-ai package is special in that it is a leaf project acting as a full
solution for ML model development that _does_ specify precise versions. By
installing this package, users will receive packages that have been more
rigorously tested together:

```text title="shark-ai METADATA snippet"
Requires-Dist: iree-base-compiler==3.2.*
Requires-Dist: iree-base-runtime==3.2.*
Requires-Dist: iree-turbine==3.2.*
Requires-Dist: sharktank==3.2.0
Requires-Dist: shortfin==3.2.0
```

This feeds back into the release process - while release candidate selection
typically flows from the base projects outwards, leaf projects are responsible
for testing regularly and ensuring that the entire collective continues to work
as expected.

### :octicons-calendar-16: Release timeline

Over the course of a release cycle there are several milestones to look out for:

* Week 0
    * Release `X.Y.0` is published (see also
      [Versioning scheme](./versioning-scheme.md))
    * Versions in source code are updated to `X.{Y+1}.0` (see also
      [Creating a patch release](#creating-a-patch-release))
    * The next release date target is set for ~6 weeks later
    * Subprojects set goals for the release
* ~1 week before the release date
    * Any unstable build/test/release workflows must be stabilized
    * Calls for release note contributions are sent out
    * Release notes are drafted
    * Release candidates are selected
    * Release candidates are tested
* Release day
    * Release candidates are promoted, release notes are published
    * The cycle repeats

Downstream projects are encouraged to test as close to HEAD as possible leading
up to each release, so there are multiple high quality candidates to choose from
and release candidate testing processes require minimal manual effort.

!!! Note

    We do not yet have a process for creating release branches. Instead, we
    choose a release candidate from nightly builds of the `main` branch. We
    also do not choose a cutoff point in advance for the release candidate
    selection.

    This process will likely need to evolve for future releases.

## :material-list-status: Release status

Stable release history:
<https://github.com/iree-org/iree/releases?q=prerelease%3Afalse>.

### iree-org projects

| Project | Package | Release status |
| -- | -- | -- |
| [iree-org/iree](https://github.com/iree-org/iree) | GitHub release (stable) | [![GitHub Release](https://img.shields.io/github/v/release/iree-org/iree)](https://github.com/iree-org/iree/releases/latest) |
| | GitHub release (nightly) | [![GitHub Release](https://img.shields.io/github/v/release/iree-org/iree?include_prereleases)](https://github.com/iree-org/iree/releases) |
| | `iree-base-compiler` | [![PyPI version](https://badge.fury.io/py/iree-base-compiler.svg)](https://pypi.org/project/iree-base-compiler) |
| | `iree-base-runtime` | [![PyPI version](https://badge.fury.io/py/iree-base-runtime.svg)](https://pypi.org/project/iree-base-runtime) |
| | `iree-base-core` | [![PyPI version](https://badge.fury.io/py/iree-base-core.svg)](https://pypi.org/project/iree-base-core) |
| | `iree-tools-tf` | [![PyPI version](https://badge.fury.io/py/iree-tools-tf.svg)](https://pypi.org/project/iree-tools-tf) |
| | `iree-tools-tflite` | [![PyPI version](https://badge.fury.io/py/iree-tools-tflite.svg)](https://pypi.org/project/iree-tools-tflite) |
| [iree-org/iree-turbine](https://github.com/iree-org/iree-turbine) | GitHub release (stable) | [![GitHub Release](https://img.shields.io/github/v/release/iree-org/iree-turbine)](https://github.com/iree-org/iree-turbine/releases/latest) |
| | `iree-turbine` | [![PyPI version](https://badge.fury.io/py/iree-turbine.svg)](https://pypi.org/project/iree-turbine) |

### Community projects

| Project | Package | Release status |
| -- | -- | -- |
| [nod-ai/amd-shark-ai](https://github.com/nod-ai/amd-shark-ai) | GitHub release (stable) | [![GitHub Release](https://img.shields.io/github/v/release/nod-ai/amd-shark-ai)](https://github.com/nod-ai/amd-shark-ai/releases/latest) |
| | `shark-ai` | [![PyPI version](https://badge.fury.io/py/shark-ai.svg)](https://pypi.org/project/shark-ai) |
| | `sharktuner` | [![PyPI version](https://badge.fury.io/py/sharktuner.svg)](https://pypi.org/project/sharktuner) |
| | `sharktank` | [![PyPI version](https://badge.fury.io/py/sharktank.svg)](https://pypi.org/project/sharktank) |
| | `shortfin` | [![PyPI version](https://badge.fury.io/py/shortfin.svg)](https://pypi.org/project/shortfin) |

### Deprecated packages

| Project | Package | Release status | Notes |
| -- | -- | -- | -- |
| [iree-org/iree](https://github.com/iree-org/iree) | `iree-compiler` | [![PyPI version](https://badge.fury.io/py/iree-compiler.svg)](https://pypi.org/project/iree-compiler) | Renamed to `iree-base-compiler`
| | `iree-runtime` | [![PyPI version](https://badge.fury.io/py/iree-runtime.svg)](https://pypi.org/project/iree-runtime) | Renamed to `iree-base-runtime`
| | `iree-runtime-instrumented` | [![PyPI version](https://badge.fury.io/py/iree-runtime-instrumented.svg)](https://pypi.org/project/iree-runtime-instrumented) | Merged into `iree[-base]-runtime`
| | `iree-tools-xla` | [![PyPI version](https://badge.fury.io/py/iree-tools-xla.svg)](https://pypi.org/project/iree-tools-xla) | Merged into `iree-tools-tf`
| [nod-ai/AMD-SHARK-ModelDev](https://github.com/nod-ai/AMD-SHARK-ModelDev) | `shark-turbine` | [![PyPI version](https://badge.fury.io/py/shark-turbine.svg)](https://pypi.org/project/shark-turbine) | Renamed to `iree-turbine`

## :material-hammer-wrench: Release mechanics

IREE cuts automated releases via a workflow that is
[triggered daily](https://github.com/iree-org/iree/blob/main/.github/workflows/schedule_candidate_release.yml).
The only constraint placed on the commit that is released is that it has
[passed certain CI checks](https://github.com/iree-org/iree/blob/main/build_tools/scripts/get_latest_green.sh).
These are published on GitHub with the "pre-release" status. For debugging this
process, see the [Release debugging playbook](../debugging/releases.md).

We periodically promote one of these candidates to a "stable" release.

## :octicons-rocket-16: Running a release

Developers authoring patches that include major or breaking changes should
coordinate merge timing and contribute release notes on the pinned issue that
tracks the next release. A pinned issue tracking the release should be filed,
based on
[release-tracker-template.md](https://github.com/iree-org/iree/blob/main/docs/website/docs/developers/general/release-tracker-template.md):
copy it, replace the placeholders, and file it with the GitHub CLI:

```bash
cp docs/website/docs/developers/general/release-tracker-template.md /tmp/release-tracker.md
# Fill in the version, release date and previous release in /tmp/release-tracker.md.
gh issue create --repo iree-org/iree \
  --title "Release Tracker vX.Y.Z - (YYYY-MM-DD)" \
  --body-file /tmp/release-tracker.md
gh issue pin <issue number> --repo iree-org/iree
```

Until the release, watch for major or breaking changes and decide whether to
batch them with this release or defer them until the next one.

### :material-check-all: Picking a candidate to promote

After approximately one month since the previous release, a new release should
be promoted from nightly release candidates.

When selecting a candidate we aim to meet the following criteria:

1. Includes packages for all platforms, including macOS and Windows
2. ⪆2 days old so that problems with it may have been spotted
3. Contains no major regressions vs the previous stable release

When you've identified a potential candidate, comment on the tracking issue with
the proposal and solicit feedback. People may point out known regressions or
request that some feature make the cut.

### :octicons-note-16: Compiling release notes

Release notes are collected on the tracking issue, where either contributors add
announcements and notable changes as they land, or they are collected on release
day.

Generate the "New contributors" list and the full changelog for the range from
the previous stable release to the candidate, e.g. with the "Generate release
notes" button when drafting a GitHub release, or:

```bash
gh api repos/iree-org/iree/releases/generate-notes \
  -f tag_name=v3.12.0 \
  -f target_commitish=iree-3.12.0rc20260917 \
  -f previous_tag_name=v3.11.0 --jq .body
```

The "Release notes" section of the
[release tracker template](https://github.com/iree-org/iree/blob/main/docs/website/docs/developers/general/release-tracker-template.md)
has the expected structure.

The header of the release notes lists the VMFB bytecode version and the HAL
module version, and whether they changed since the previous release:

* VMFB bytecode version: `IREE_VM_BYTECODE_VERSION_MAJOR` and
  `IREE_VM_BYTECODE_VERSION_MINOR`.
* HAL module version: `IREE_HAL_MODULE_VERSION_LATEST`.

### :octicons-package-dependents-16: Promoting a candidate to stable

1. Push the stable tag `vX.Y.Z` at the candidate's commit. Only release
    maintainers can create `v*` tags.

    Create the tag locally and verify its commit. A
    [tag ruleset](https://github.com/iree-org/iree/rules) prevents release tags
    (`iree-*` and `v*`) from being moved or deleted after they are pushed.

    ```bash
    git fetch upstream main tag iree-3.1.0rc20241119
    git tag -a v3.1.0 iree-3.1.0rc20241119 -m "Version 3.1.0 release."
    git rev-parse 'v3.1.0^{commit}'  # Must print the candidate's commit.
    git merge-base --is-ancestor 'v3.1.0^{commit}' upstream/main  # Fails if the commit is not on main.
    ```

    * The commit must be on `main`. The candidate tag does not guarantee this,
        because anyone with write access can create an `iree-*` tag at any
        commit.
    * The commit must contain `publish_pypi.yml`, because GitHub runs the
        version of the workflow at the tagged commit.

    Push the tag:

    ```bash
    git push upstream refs/tags/v3.1.0  # Pushes only the tag.
    ```

    This starts the
    [Publish to PyPI](https://github.com/iree-org/iree/actions/workflows/publish_pypi.yml)
    workflow, which performs the following steps:

    * Build and attest all packages with the stable version, which takes about
        four hours
    * Run the package tests
    * Create the draft GitHub release `v3.1.0` with the files and their
        attestation bundles
    * Wait for approval, then upload the wheels to PyPI with
        [trusted publishing](https://docs.pypi.org/trusted-publishers/)

    Review the run, then approve the `pypi` environment. The approval must come
    from a release maintainer other than the one who pushed the tag. Approve
    within five days, before the build artifacts expire.

    If the run fails, re-run only the failed jobs. Files that are already on
    PyPI are skipped.

2. Complete the draft release `v3.1.0` after the packages are available on
    PyPI:

    * Paste the release notes from the release tracking issue.

        The release notes can also be set from the command line:

        ```bash
        gh issue view <issue number> --repo iree-org/iree --json body --jq .body \
          | tr -d '\r' \
          | awk 'started { print; next } prev == "---" && $0 == "---" { started = 1 } { prev = $0 }' \
          > notes.md
        gh release edit v3.1.0 --repo iree-org/iree --notes-file notes.md
        ```

    * Publish the release. Uncheck the option for "pre-release", and check the
        option for "latest" and hit publish.

        Published releases are immutable. Their files cannot be added, replaced
        or deleted.

        ![promote_release](./release-latest.png)

        Or via the CLI:
        `gh release edit v3.1.0 --repo iree-org/iree --draft=false --latest`.

3. Release the iree-turbine packages, following
   [iree-turbine's release docs](https://github.com/iree-org/iree-turbine/blob/main/docs/infra/releasing.md).

4. Increment the versions in source code to the next minor release, so that
   nightly releases sort after the new stable release (see
   [Versioning scheme](./versioning-scheme.md)): set `package-version` to
   `X.{Y+1}.0.dev` in `compiler/version.json`, `runtime/version.json` and
   `core/python/version.json`,
   e.g. <https://github.com/iree-org/iree/pull/23866>.

5. Complete any remaining checkbox items on the release tracking issue then
   close it and open a new one for the next release.

## :octicons-stack-16: Creating a patch release

1. Create a new branch.

    Checkout the corresponding stable release and create a branch
    for the patch release:

    <!-- TODO(scotttodd): Does this need a branch, or would just a tag work? -->

    ```shell
    git checkout v3.12.0
    git checkout -b release/3.12.1
    ```

    Do not name the branch `vX.Y.Z`, because it would conflict with the stable
    tag.

2. Apply and commit the patches.

3. Set the patch level:

    * Adjust `compiler/version.json` if patches are applied to the compiler.

    * Adjust `runtime/version.json` if patches are applied to the runtime.

    * Adjust `core/python/version.json` if patches are applied to the core
      Python package.

4. Push all changes to the new branch.

5. Trigger the
    [_Oneshot candidate release_ workflow](https://github.com/iree-org/iree/actions/workflows/oneshot_candidate_release.yml)
    to create a candidate release `iree-X.Y.ZrcYYYYMMDD` for testing.

    * Select to run the workflow from the patch branch.

    * Set the type of build version to produce to "rc".

6. Promote the candidate as described in
    [Promoting a candidate to stable](#promoting-a-candidate-to-stable), with
    the following differences:

    * The commit must be on the patch branch instead of `main`:

        ```bash
        git merge-base --is-ancestor 'v3.12.1^{commit}' upstream/release/3.12.1
        ```

    * The workflow publishes only the packages at version `X.Y.Z`. The other
        packages are unchanged.

    * Mark the GitHub release as "latest" only if no newer minor version has
        been released. For example, 3.12.1 is not the latest release after
        3.13.0.

## :octicons-cross-reference-16: Useful references

* [Chapter 24: Continuous Delivery](https://abseil.io/resources/swe-book/html/ch24.html)
  in the
  [_Software Engineering at Google_ Book](https://abseil.io/resources/swe-book)
* [Chapter 8: Release Engineering](https://sre.google/sre-book/release-engineering/)
  in the
  [_Site Reliability Engineering at Google_ Book](https://sre.google/sre-book/table-of-contents/)
* [RELEASE.md](https://github.com/pytorch/pytorch/blob/main/RELEASE.md) in the
  [PyTorch repository](https://github.com/pytorch/pytorch)
* [ONNX Releases](https://onnx.ai/onnx/repo-docs/OnnxReleases.html) for the
  [ONNX project](https://github.com/onnx/onnx)
