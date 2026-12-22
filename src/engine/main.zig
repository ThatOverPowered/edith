//! Edith: Muse Glimmer 1.5 30B for Claude Code on one RX 9070 XT. `usage` has the commands.
const std = @import("std");
const vk = @import("vk.zig");
const engine = @import("engine.zig");
const cmds = @import("cmds.zig");
const c = vk.c;

const usage =
    \\Edith: Muse Glimmer 1.5 30B for Claude Code on one RX 9070 XT.
    \\
    \\  edith serve [--port P] [--ctx N] [--cache-gib G] [--search URL]    the API at http://127.0.0.1:P
    \\      --port 8000, --ctx 262144 and --cache-gib 8 (RAM for the conversations) unless told otherwise;
    \\      --search takes a SearXNG, as http://127.0.0.1:8888, and gives Claude Code its web search
    \\
    \\To check and measure the engine:
    \\  edith gen [-n N] [--no-draft] < [[ids...], ...]        N greedy tokens per prompt, ids as JSON
    \\  edith kld --base FILE [--kv f16] [--chunks N]          KLD against the logits of llama-perplexity
    \\  edith mmtest                                           matrix kernels against a CPU reference
    \\  edith prof [--fill N [--fake]] [-n N] [--prefill]      GPU time per kernel with N tokens in the cache (--fake: not read)
    \\  edith trace [-n N] < [[ids...], ...]                   what the draft proposed and Muse chose, to simulate changes
    \\  edith kvloss < [[ids...], ...]                         what the compressed cache loses against F16
    \\  edith tokenize [--no-special] < text                   ids as JSON
    \\  edith render < request                                 the prompt of a /v1/messages request
    \\
    \\All of them take --model FILE, and --draft FILE those that use the draft (render needs neither).
    \\
;

/// What to do about an error of starting up; null for the others.
fn advice(e: anyerror) ?[]const u8 {
    return switch (e) {
        error.MissingModel => "--model FILE is missing",
        error.NotGguf, error.GgufVersion, error.TruncatedGguf, error.InconsistentParse => "that is not a whole GGUF file: compare its sha256 with the one in README.md",
        error.AnotherModel, error.MissingTensor, error.MissingMetadata, error.UnsupportedFormat, error.UnknownType, error.UnknownPreTokenizer => "Edith only runs the two files that README.md names",
        error.NoDiscreteGpu, error.NoComputeQueue, error.MissingFeatures, error.MatrixLayoutNotSupported => "Edith needs an RX 9070 XT with Mesa's RADV driver; README.md says which version was tested",
        else => null,
    };
}

pub fn main(init: std.process.Init) !u8 {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const cmd = if (args.len > 1) args[1] else "";
    var buf: [4096]u8 = undefined;
    var fw: std.Io.File.Writer = .init(.stdout(), init.io, &buf);
    const x = cmds.Ctx{ .gpa = init.gpa, .io = init.io, .args = args, .out = &fw.interface };
    defer x.out.flush() catch {};
    if (std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "-h")) {
        try x.out.writeAll(usage);
        return 0;
    }
    if (x.unknown()) |o| {
        std.debug.print("unknown option {s}; edith --help lists them\n", .{o});
        return 2;
    }
    inline for (cmds.table) |t| if (std.mem.eql(u8, cmd, t[0])) {
        const r = t[1](x);
        if (vk.validation_errors > 0) {
            std.debug.print("{d} validation errors\n", .{vk.validation_errors});
            return 1;
        }
        return if (r) |ok| @intFromBool(!ok) else |e| {
            if (advice(e)) |a| std.debug.print("{s}\n", .{a});
            return e;
        };
    };
    std.debug.print("{s}", .{usage});
    return 2;
}

test { // Zig only runs the tests of the files that are named here
    _ = @import("api.zig");
    _ = @import("chat.zig");
    _ = @import("draft.zig");
    _ = @import("reply.zig");
    _ = @import("schema.zig");
    _ = @import("search.zig");
    _ = @import("stats.zig");
    _ = @import("store.zig");
    _ = @import("tokenizer.zig");
    _ = @import("vmath.zig");
}
