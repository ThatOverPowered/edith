# edith-monitor

A small window that shows what Edith is doing, how fast, and how busy the computer is. [Edith](../../tree/edith) is the engine that runs Muse Glimmer 1.5 30B for Claude Code on a Radeon RX 9070 XT, and has its own branch in this repository.

It has three pages: a summary with few figures, the performance, and the conversations. The tabs at the bottom, the arrows, Tab, Space and Enter change the page; Esc and q close it. It is in English, or in Spanish if your system is.

## Install

You need [Zig 0.17.1](https://ziglang.org/download/), and:

| | |
|---|---|
| Arch, CachyOS | `sudo pacman -S wayland freetype2 fontconfig` |
| Fedora | `sudo dnf install wayland-devel freetype-devel fontconfig` |
| Debian, Ubuntu | `sudo apt install libwayland-dev libwayland-bin libfreetype-dev fontconfig` |

I have only tested the first row, on KDE Plasma. The window needs a Wayland desktop. GNOME leaves the title bar to each program, and this one has none. On a scaled screen the desktop enlarges the picture, so the text is a little blurred. Screen readers cannot read it, because the window is a drawn picture; the same figures are in the file that Edith writes (see below).

```sh
git clone --single-branch -b monitor https://github.com/ThatOverPowered/edith edith-monitor
cd edith-monitor
zig build -Doptimize=ReleaseSafe
install -Dm755 zig-out/bin/edith-monitor ~/.local/bin/edith-monitor
mkdir -p ~/.local && cp -r share ~/.local/     # its icon and its entry in the application menu
```

The menu finds it if `~/.local/bin` is in the `PATH` of your session. From a terminal, run `edith-monitor [PORT]`; the port is 8000 if you leave it out.

## What it reads

- `$XDG_RUNTIME_DIR/edith-<port>.json`, which `edith serve` writes. It sends nothing to the server.
- The graphics card's counters in sysfs, `/proc/stat` and `/proc/meminfo`.
- `projects/*/*/subagents/*.meta.json` in Claude Code's configuration, for the name of each agent's task. It looks in `$CLAUDE_CONFIG_DIR` or, without it, in every `~/.claude*`.

It writes no files, and its only connection is to the desktop.

## What it costs

It draws on the processor, so all the video memory is left for Edith. Once a second it reads and draws, and it sends the picture only if it changed. Minimized or on another desktop, it stops until you can see it again.

## What the figures mean

- **The bars** are the pace of the last minute, one per second. The highest one is the fastest second.
- **Draft**: tokens written per pass over the model, thanks to the draft. The speed of writing depends on it, and one pass can check 16. *Performance* adds the share of proposed tokens that were right. It stays far from 100%, because the draft proposes several ways to go on from the same place.
- **Writing**: tokens, and the mean pace of one conversation. When two write at once each is slower, but together they are faster.
- **Cache**: the share of the prompts that Edith did not have to read again. **In RAM** is what the conversations it keeps take up.
- **VRAM full**: less than 256 MiB free. If it fills up, the driver moves part of the model to RAM and Edith becomes very slow. Close what uses the graphics card.
- **GPU** in orange: its hottest point is at 105 °C or more. Below that it is normal while Edith works; at 110 °C the card slows down.
- **Not responding**: there is work, and Edith has not written its state for 3 seconds. If it lasts, restart the server.

## To work on it

Changes go first to the [`monitor-dev`](../../tree/monitor-dev) branch. `zig build test` runs the tests, and `EDITH_MONITOR_DUMP=DIR zig build test` also saves a picture of every state in DIR, in both languages. Each text is written in both languages where it is shown: `tr("Idle", "En reposo")`.

## License

[MIT](LICENSE). The files in `protocols/` come from the Wayland project and carry their own licences, also MIT.
