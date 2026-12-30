<div align="center">
  <p align="center">
    <img src="media/logo.png" alt="Mycroft" width="156" height="156" />
  </p>
  <h1 align="center">Mycroft</h1>
  <p align="center">
    <em>Standalone lossless JPEG and compact AV1 still image codecs in Rust.</em>
  </p>
  <p align="center">
    <a href="https://github.com/bitanxious/mycroft/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/bitanxious/mycroft/ci.yml?branch=main&style=flat-square&label=ci&color=111111" alt="ci" /></a>
    <img src="https://img.shields.io/badge/rust-2024-111111?style=flat-square" alt="rust 2024" />
    <img src="https://img.shields.io/badge/unsafe-forbidden%20in%20core-111111?style=flat-square" alt="unsafe forbidden in core" />
    <img src="https://img.shields.io/badge/license-mit-111111?style=flat-square" alt="license mit" />
  </p>
  <p align="center">
    <a href="#codecs">Codecs</a> |
    <a href="#benchmarks">Benchmarks</a> |
    <a href="#workspace">Workspace</a> |
    <a href="#build-and-test">Build and Test</a>
  </p>
</div>

Mycroft is a standalone Rust image codec workspace extracted from Enola H. It provides bit-exact JPEG entropy recompression (`photo-1` and parallel-strip `photo-2`) and near-lossless AV1 intra still re-encoding (`still-1`) with a self-contained codec registry.

## Codecs

| ID | Name | Mode | Description |
| ---: | --- | --- | --- |
| 3 | `photo-1` | Exact | Bit-exact JPEG recompression using context-modelled arithmetic coding |
| 4 | `still-1` | Close | Compact AV1 still re-encoding (`libaom`, `rav1d`, and neural probability mixing) restoring to PNG or RGB |
| 6 | `photo-2` | Exact | Parallel strip-based bit-exact JPEG recompression with zstd-cacheable model tables |

## Benchmarks

Lossless JPEG recompression (`photo-1` and SIMD/parallel-strip `photo-2`), recorded in `--release` on an AMD Ryzen Threadripper 9960X (`rustc 1.94.0`):

| Image | Raw Size (B) | `photo-1` Size (B) | `photo-2` Size (B) | `photo-1` Decode (ms) | `photo-2` Decode (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `portrait.jpg` | 4,598 | 2,780 | 2,785 | 11.17 | 11.03 |
| `standard.jpg` | 8,958 | 6,284 | 6,289 | 19.25 | 19.26 |
| `wide.jpg` | 2,625 | 1,748 | 1,753 | 6.39 | 6.35 |

## Workspace

| Crate | Path | Role |
| --- | --- | --- |
| `mycroft` | `src/mycroft` | Top-level library exposing `Still`, `StillCodec`, `Photo`, `Photo2`, `Codecs`, and registration helpers |
| `mycroft-simd` | `src/simd` | Audited NEON, AVX2, and scalar SIMD kernels for `photo-1` and `photo-2` |
| `mixing` | `src/mixing` | Neural probability mixer and model tables used by `still-1` and `rav1d` |
| `still` | `src/still` | Safe wrapper over `libaom-sys` AV1 still encoding |
| `rav1d` | `src/rav1d` | Patched `rav1d` AV1 decoder (excluded sibling crate; patches in `src/patches/`) |

## Build and Test

Requires Rust 1.94+ (Edition 2024). On Linux, install `nasm` before building (`still` compiles `libaom-sys`):

```bash
sudo apt-get update && sudo apt-get install -y nasm
```

Run checks and tests:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

## License

[MIT](LICENSE).
