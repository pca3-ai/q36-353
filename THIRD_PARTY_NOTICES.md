# Third-party notices

The matched release contains language and vision-projector GGUF files under
the [Apache License 2.0](LICENSES/Apache-2.0.txt). The GGUFs are quantized or
converted from the [Qwen team's Qwen3.6-35B-A3B model](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/tree/995ad96eacd98c81ed38be0c5b274b04031597b0)
and come from the pinned [ggml-org GGUF revision](https://huggingface.co/ggml-org/Qwen3.6-35B-A3B-GGUF/tree/3d8df365c4f151fb00629e8d9f2a2b6a4f8b441a).

Tokenizer and GGUF compatibility work was informed by llama.cpp, which also
serves as a test oracle. [llama.cpp MIT license](LICENSES/llama.cpp-MIT.txt)

The q36 inference library uses public macOS Foundation, Metal, and Mach
interfaces supplied by the operating system.
