# Ugla documentation

Ugla is an open-source inference engine for AMD Strix-class machines that
serves text, embedding, speech, image and video models over
OpenAI-compatible APIs. Ugla is developed by RuneForgeAI; it began as a fork
of the C++ version of Gufo (the pre-0.39 line) and is its own project now.
These pages explain how to install it, run models, and extend it with your
own.

## Get started

1. [Install](install.md): container, Debian package, Nix, source or Windows.
2. [Models](models/README.md): what each official model does, the files to
   download and the speed to expect.
3. [Command line](cli.md): the `gufo` commands and their main options.
4. [Server](server.md): the HTTP API, clients, llama-swap and exposure.

## Run it well

- [Cache](cache.md): how Ugla reuses work across requests, and how to size it.
- [Troubleshooting](troubleshooting.md): diagnostics, logs and common failures.
- [Benchmarks](benchmarks.md): how the published speeds are measured.
- [Gemma 4 26B speed-campaign baseline](speed-campaign-baseline-gemma4-26b.md): the measured Phase 0 baseline for the resident model.
- [Bifröst Second Brain inference offload](BIFROST_SECOND_BRAIN_INFERENCE_OFFLOAD_2026-11-19.md): Gufo as the optional Z13 inference worker for Bifröst.
- [Versions](versions.md): what a release promises and where it's published.

## Extend it

- [Extensions](extensions.md): add community models to your Ugla.
- [Writing an extension](writing-extensions.md): port a model of your own.
- [Extension API](extension-api.md): versions and the contracts a provider
  implements.

## About

- [Reference projects](reference-projects.md): the open-source engines Ugla
  builds on.

## Contribute

Developer documentation, design records and per-model evidence live in
[`internal/`](internal/development.md), in the repository only. Start with
[development](internal/development.md) and [testing](internal/testing.md).
