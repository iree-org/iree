---
date: 2026-12-01
authors:
  - rodburns
categories:
  - Community
tags:
  - Ecosystem
  - Releases
---

# IREE ecosystem roundup: November 2026

![IREE newsletter, November 2026](./ecosystem-roundup-2026-11-banner.png)

Welcome to the November roundup of news from across the IREE ecosystem.

Maximilian Bartel set out his priorities as chair of the IREE Technical
Steering Committee (TSC) on the LF AI & Data blog, and IREE 3.14 shipped with
work on quantization, data tiling and reproducible builds.

Below, you'll find these stories alongside a proposal for encoding-aware tensor
storage, updated guidelines for contributing with AI tools, and highlights from
the community.

## Maximilian Bartel sets out priorities as IREE TSC chair

In a post on the LF AI & Data blog,
[Supporting IREE's continued development as TSC Chair](https://lfaidata.foundation/blog/2026/11/25/supporting-irees-continued-development-as-tsc-chair/),
Maximilian Bartel names four areas where he sees collaboration mattering most:
maintaining and extending hardware backends, strengthening model importers and
StableHLO integration, making IREE easier to use for both traditional inference
and generative AI, and contributing to upstream MLIR.

He also describes the goal of first-party StableHLO support as the entry point
to IREE's main compiler, an end-to-end example for running LLMs with the IREE
runtime, and making it easier for hardware teams to bring up and maintain NPU
backends. Both IREE community meetings and TSC meetings are open to everyone.

## IREE 3.14 improves quantization and data tiling

[IREE 3.14](https://github.com/iree-org/iree/releases/tag/v3.14.0) was released
on 16 November with 109 pull requests since 3.13. Highlights include:

* Quantized convolutions now convert to integer math, and constant 4-bit and
  2-bit quantized weights are packed into `i4`/`i2` storage.
* Experimental early data tiling during global optimization, enabled with
  `--iree-opt-experimental-early-data-tiling`.
* New LinalgExt ops `group_matmul` and `group_mmt4d` for mixture-of-experts
  (MoE) models, the counterpart of PyTorch's `grouped_mm`.
* f16 and bf16 matrix multiply support for the RISC-V vector extension, and
  packed f32 layouts for Wasm SIMD128.
* Reproducible `.vmfb` files and build provenance attestations for release
  candidates.

The release also contains breaking changes, including a new operand form for
`iree_linalg_ext.sort` and an update to Tracy 0.15, so check the release notes
before upgrading. Seven people made their first contribution to IREE in this
release.

## Proposal: encoding-aware tensor storage across compiler boundaries

Jelle Schuhmacher has published a
[proposal for encoding-aware tensor storage](https://hackmd.io/kz7H6nB9QpumlKHvBwjgeg).
It addresses a class of bugs where the producers, transformations and consumers
of a tensor disagree about how its logical values map to stored bits, which
shows up with sub-byte types such as `i4` and with tiled or padded layouts.

The proposal sets out shared contracts for storage sizes and bit-accurate
element locations, a single source of truth for parameter ranges, a proof
before any byte-level copy, and a general device fallback when no such proof
exists. Feedback is welcome.

## Contributing guidelines allow wider AI tool use

The TSC has updated the
[AI tool use policy](https://github.com/iree-org/iree/blob/main/CONTRIBUTING.md#ai-tool-use)
in the IREE contributing guidelines. AI tools may now be used for all
contributions, including PR descriptions, commit messages, issues and reviews,
and noting AI assistance is now optional.

In return, the policy makes human ownership explicit. The human author is fully
responsible for every contribution, must review the complete change and be
able to explain it before asking others to review it, must answer review
questions themselves, and owns the change after it is merged. AI agents need a
human to approve the final change before opening a pull request or posting an
issue, comment or review. Reviews from automated review tools do not count
toward merging.

A new
[extractive contributions](https://github.com/iree-org/iree/blob/main/CONTRIBUTING.md#extractive-contributions)
section describes how maintainers handle contributions that cost more review
time than they are worth, with or without AI tools.

## Toradex runs LLMs and VLMs on the Verdin iMX95

Toradex published
[a blog post on running LLMs and VLMs on the Verdin iMX95](https://www.toradex.com/blog/roofline-llms-vlms-verdin-imx95)
with Roofline, in which Juan Pisula shows how to use both the CPU and the NPU
to improve performance and efficiency.

## IREE community meeting

The 25 November community meeting featured a talk on building an IREE backend
for a custom FPGA accelerator, from LLM to hardware. Watch the recording
[on YouTube](https://www.youtube.com/watch?v=LddPfbArbu4).

## The IREE community took IREE to the browser and to bare metal

A few highlights from the community this month:

* **QuantStack:** Anutosh Bhat's
  [Train in Your Tab](https://notebook.link/blog/train-in-your-tab/#taking-pytorch-to-webgpu-with-iree)
  runs PyTorch training on WebGPU inside JupyterLite, with the IREE compiler and
  runtime running in the browser too. The post includes editable notebooks for
  MNIST training, object detection, depth estimation and speech to text.
* **Embecosm:** Pietra Ferreira continued the series on bringing up IREE on a
  bare-metal microcontroller.
  [Part 4](https://embecosm.com/2026/11/04/howto-bringing-up-iree-on-a-bare-metal-microcontroller-part-4/)
  shares work across a four-core cluster with one hardware barrier, and
  [Part 5](https://embecosm.com/2026/11/18/howto-bringing-up-iree-on-a-bare-metal-microcontroller-part-5/)
  builds a hand-written matrix multiplication baseline to compare IREE against.

Building something with IREE? We'd like to hear about it. Share it on the
[IREE Discord server](https://discord.gg/wEWh6Z9nMU) or the
[iree-technical-discussion email list](https://lists.lfaidata.foundation/g/iree-technical-discussion).
