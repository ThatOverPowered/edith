# Edith

An inference engine for one model, one graphics card and one client: it runs **Muse Glimmer 1.5 30B** on a **Radeon RX 9070 XT** (16 GB) and answers **Claude Code** the way Anthropic's API would. Written from scratch in Zig and Vulkan, with nothing to install at run time beyond the graphics driver.

| | Edith | llama.cpp |
|---|---:|---:|
| Writing, with 249,000 tokens of context | **103 tok/s** | 41 |
| Writing, with 126,000 tokens of context | **110 tok/s** | 58 |
| Writing, short coding sessions | **127 tok/s** | 53 |
| Reading a prompt of 21,500 tokens | **1,883 tok/s** | 1,408 |
| Reading a prompt of 249,000 tokens | **1,266 tok/s** | 917 |
| First token, short prompt | **48 ms** | 179 ms |

Edith's writing speeds are medians of seven coding sessions, with reasoning and the sampling Meta recommends. They depend on the text: with the context full, the sessions went from 81 to 134 tok/s. llama.cpp (`80d05b1`, Vulkan) has the same model and the best configuration found for each row; with long contexts it was measured with one or two sessions, and with 237,000 tokens instead of 249,000. Both ran on 2026-12-22 on the machine below, whose video memory is overclocked by 4 %. The status file and the start-up messages came later; they do not touch the inference, and the full run has not been repeated.

## What you need

- A Radeon RX 9070 XT. Other cards are untested, and the memory is planned for its 16 GB.
- 32 GB of RAM. The cache of conversations takes 8.4 GiB of it; `--cache-gib` changes that.
- 64-bit Linux with Mesa's RADV driver. The start-up check says so if the driver lacks something.
- [Claude Code](https://claude.com/claude-code). Tested with 2.1.354.

It was developed and measured on a Ryzen 7 5800X3D with Linux 7.3.9 and Mesa 27.0.0-devel. Nobody has tried it on another machine yet: if you do, an issue with the result helps, good or bad.

## Install

**1. Build it.** You need [Zig 0.17.1](https://ziglang.org/download/), `glslc` and the Vulkan loader:

| | |
|---|---|
| Arch, CachyOS | `sudo pacman -S vulkan-radeon vulkan-icd-loader shaderc` |
| Fedora | `sudo dnf install mesa-vulkan-drivers vulkan-loader-devel glslc` |
| Debian, Ubuntu | `sudo apt install mesa-vulkan-drivers libvulkan-dev glslc` |

Only the first row has been tested, with shaderc 2026.5. Then:

```sh
git clone --single-branch https://github.com/ThatOverPowered/edith
cd edith/src
zig build -Doptimize=ReleaseSafe
install -Dm755 zig-out/bin/edith ~/.local/bin/edith
cd ..
```

The binary is made for the processor that builds it.

**2. Download the model** (13.1 GB) and its draft (1.9 GB), which proposes the tokens that Muse then checks. Edith runs these two files and no others:

```sh
mkdir -p ~/.local/share/edith && cd ~/.local/share/edith
curl -L -C - -O https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf
curl -L -C - -O https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/main/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
sha256sum -c <<'EOF'
918bf98a2073289dae48e07bfcd3de764140a68ae1fda41e472cc99328ad4de1  Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf
f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
EOF
cd -
```

**3. Give Claude Code a configuration of its own,** so that your usual one stays as it is:

```sh
mkdir -p ~/.claude-edith && cp dist/settings.json ~/.claude-edith/
```

## Use

Start the server, and wait for `listening`:

```sh
cd ~/.local/share/edith
~/.local/bin/edith serve --model Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf --draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
```

In another terminal, from your project:

```sh
CLAUDE_CONFIG_DIR=~/.claude-edith claude
```

| Option | |
|---|---|
| `--ctx 131072` | Half the context: 0.5 GiB less of VRAM, and a little faster when it is full. Set `CLAUDE_CODE_MAX_CONTEXT_TOKENS` to `125000` in `settings.json` too |
| `--port 8001` | Another port. Change `ANTHROPIC_BASE_URL` in `settings.json` too |
| `--cache-gib 12` | More RAM for the conversations, if you run more than about 28 agents at once |
| `--search http://127.0.0.1:8888` | Web search, through a [SearXNG](https://docs.searxng.org/) with `json` among its `search.formats`. Without it, Claude Code is told that search is unavailable |

`edith --help` lists the rest. The server only listens on `127.0.0.1` and has no password: any program on your computer can use it.

**As a service.** [`dist/edith.service`](dist/edith.service) runs Edith with systemd, and starts it again if the GPU fails:

```sh
install -Dm644 dist/edith.service ~/.config/systemd/user/edith.service
systemctl --user daemon-reload
systemctl --user start edith
journalctl --user -fu edith
```

## What works in Claude Code

Reasoning and its effort levels, tools, subagents in parallel, deferred tools, structured output, web search, compaction, cancelling and prompt caching. Several agents share the card: two write in each pass, and long prompts are read one at a time while the others go on writing.

What does not:

- **Images and PDF.** Muse is told that it cannot see them, and how to get the text out of a PDF.
- **The automatic permission mode.** Its safety check needs a Claude model; use another mode.

## If something goes wrong

- **`WARNING: … of VRAM too few`** or **`the VRAM is full`**: at 256K Edith peaks at 15.2 GiB with the desktop included. Close what uses the graphics card, such as games or browsers with video, or use `--ctx 131072`. Going over does not stop it, but it becomes very slow.
- **`the GPU failed`**: the server ends. The kernel's log (`journalctl -k`) has the reason; the service above starts it again.
- **`port 8000 is taken`**: another server is running, maybe another Edith.
- **`radv is not a conformant Vulkan implementation`**: harmless, the driver says it at every start.
- **It is slow with several agents**: they share the speed. The server prints the figures of each reply.

## How it works

- **The draft.** Muse alone could not go past some 50 tok/s here, because each pass reads 12 GB of weights. DFlash-2 proposes a tree of 16 tokens in one go, Muse checks them all in a single pass, and each token is still drawn from Muse's own distribution: the draft changes the speed, not the text. What repeats something already in the conversation is copied from there, up to 31 tokens per pass.
- **The cache.** Keys take 6 bits and values 4 in the layers that see the whole context, and 16 in the others. Against llama.cpp with the whole cache in 16 bits, the KL divergence is 0.0018 and the most likely token is the same 98.2 % of the time.
- **The prefixes.** Every page of 256 tokens is also kept in RAM, so going back to a conversation, or starting a subagent with the same instructions, does not read them again.

`edith serve` writes what it is doing to `$XDG_RUNTIME_DIR/edith-<port>.json` twice a second, without any text of the conversations. The [`monitor`](../../tree/monitor) branch has a small window that shows it. The format is in [`src/engine/stats.zig`](src/engine/stats.zig).

## To work on it

| Branch | |
|---|---|
| [`edith`](../../tree/edith) | the engine, as it is meant to be used |
| [`edith-dev`](../../tree/edith-dev) | the engine, in development: changes go here first |
| [`monitor`](../../tree/monitor) | the window that shows what it is doing |
| [`monitor-dev`](../../tree/monitor-dev) | the window, in development |

The two programs share no code or history: each branch has only its own files. `zig build test` runs the unit tests, `edith mmtest` compares the matrix kernels with the CPU, `edith prof` times each kernel, and `EDITH_VALIDATE=1` turns on the Vulkan validation layers.

## License

[MIT](LICENSE). Some tables and the reference dequantization come from llama.cpp, also [MIT](src/third_party/llama.cpp/LICENSE); the Vulkan headers are Khronos's, [Apache 2.0 or MIT](src/third_party/Vulkan-Headers/LICENSE.md). The model is not part of this repository: Muse Glimmer 1.5 is Meta's, under Apache 2.0.

This project is not affiliated with Anthropic, Meta or AMD.
