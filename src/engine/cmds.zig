//! Commands that check and measure the engine; `edith --help` lists them.
const std = @import("std");
const vk = @import("vk.zig");
const gguf = @import("gguf.zig");
const engine = @import("engine.zig");
const draft = @import("draft.zig");
const tokenizer = @import("tokenizer.zig");
const api = @import("api.zig");
const chat = @import("chat.zig");
const vm = @import("vmath.zig");
const c = vk.c;
const Engine = engine.Engine;

pub const Ctx = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    args: []const [:0]const u8,
    out: *std.Io.Writer,

    pub fn opt(x: Ctx, name: []const u8) ?[:0]const u8 {
        for (x.args, 0..) |a, i| if (std.mem.eql(u8, a, name) and i + 1 < x.args.len) return x.args[i + 1];
        return null;
    }

    pub fn has(x: Ctx, name: []const u8) bool {
        for (x.args) |a| if (std.mem.eql(u8, a, name)) return true;
        return false;
    }

    pub fn int(x: Ctx, name: []const u8, default: u32) !u32 {
        return if (x.opt(name)) |v| std.fmt.parseInt(u32, v, 10) catch badOption(name, "a whole number") else default;
    }

    /// An option that does not exist: a misspelled one would be ignored.
    pub fn unknown(x: Ctx) ?[]const u8 {
        const known = [_][]const u8{ "--model", "--draft", "--no-draft", "--ctx", "--kv", "--port", "--cache-gib", "--search", "-n", "--seed", "--temp", "--base", "--chunks", "--decode", "--tree", "--fill", "--fake", "--prefill", "--shared", "--no-special" };
        for (x.args[@min(2, x.args.len)..]) |a| if (std.mem.startsWith(u8, a, "-")) {
            for (known) |k| {
                if (std.mem.eql(u8, a, k)) break;
            } else return a;
        };
        return null;
    }

    pub fn load(x: Ctx, o_: engine.Options) !*Engine {
        var o = o_;
        if (x.opt("--kv")) |k| o.kv = std.meta.stringToEnum(engine.KvFmt, k) orelse return error.UnknownKvFormat;
        const model = x.opt("--model") orelse return error.MissingModel;
        if (o.ctx > engine.max_ctx) return badOption("--ctx", std.fmt.comptimePrint("no more than {d} tokens", .{engine.max_ctx}));
        try vk.init("edith");
        const t = now();
        const free = vk.vramBudget(); // before loading: what goes to RAM for lack of room no longer counts afterwards
        const d: ?[*:0]const u8 = if (x.has("--no-draft") or !o.draft) null else if (x.opt("--draft")) |p| p.ptr else null;
        const e = try Engine.init(x.gpa, model, d, o);
        std.debug.print("loaded in {d:.1} s: weights {d} MiB, caches and activations {d} MiB\n", .{ now() - t, e.arena.reserved() >> 20, e.work.reserved() >> 20 });
        const took = free.usage + e.arena.reserved() + e.work.reserved();
        if (took > free.budget) std.debug.print("WARNING: {d} MiB of VRAM too few: part of the model goes to RAM and everything will be slow; close other programs\n", .{(took - free.budget) >> 20});
        return e;
    }
};

pub const table = .{ .{ "gen", gen }, .{ "kld", kld }, .{ "mmtest", mmtest }, .{ "prof", prof }, .{ "trace", trace }, .{ "kvloss", kvloss }, .{ "tokenize", tokenize }, .{ "render", render }, .{ "serve", @import("server.zig").serve } };

pub fn badOption(name: []const u8, wanted: []const u8) error{InvalidOption} {
    std.debug.print("{s} needs {s}\n", .{ name, wanted });
    return error.InvalidOption;
}

pub fn now() f64 {
    var ts: c.struct_timespec = undefined;
    _ = c.clock_gettime(c.CLOCK_MONOTONIC, &ts);
    return @as(f64, @floatFromInt(ts.tv_sec)) + @as(f64, @floatFromInt(ts.tv_nsec)) * 1e-9;
}

pub fn readStdin(gpa: std.mem.Allocator) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    while (true) {
        try buf.ensureUnusedCapacity(gpa, 1 << 16);
        const room = buf.unusedCapacitySlice();
        const n = c.read(0, room.ptr, room.len);
        if (n < 0) return error.StdinRead;
        if (n == 0) return buf.toOwnedSlice(gpa);
        buf.items.len += @intCast(n);
    }
}

/// Pages 0, 1, 2... for the commands that keep a single sequence.
fn identity(gpa: std.mem.Allocator, e: *const Engine) ![]u32 {
    const p = try gpa.alloc(u32, e.n_pages);
    for (p, 0..) |*x, i| x.* = @intCast(i);
    return p;
}

const eot = [_]u32{ 200008, 200001 };

fn isEnd(t: u32) bool {
    return t == eot[0] or t == eot[1];
}

fn gen(x: Ctx) !bool {
    const n = try x.int("-n", 32);
    const text = try readStdin(x.gpa);
    defer x.gpa.free(text);
    const prompts = try std.json.parseFromSlice([][]u32, x.gpa, text, .{});
    defer prompts.deinit();
    const e = try x.load(.{ .ctx = try x.int("--ctx", 32768) });
    defer e.deinit();
    const pages = try identity(x.gpa, e);
    defer x.gpa.free(pages);
    const temp: f32 = @floatFromInt(try x.int("--temp", 0));
    var prng: std.Random.DefaultPrng = .init(try x.int("--seed", 1));
    try x.out.writeAll("[");
    for (prompts.value, 0..) |ids, pi| {
        try x.out.writeAll(if (pi == 0) "[" else ", [");
        var toks: std.ArrayList(u32) = .empty;
        defer toks.deinit(x.gpa);
        try toks.appendSlice(x.gpa, ids);
        var lookup: draft.Lookup = .{};
        defer lookup.deinit(x.gpa);
        const t0 = now();
        try e.prefill(ids, 0, pages, 1);
        const t1 = now();
        var tok = (try draft.dist(e.tokenRow(0), .{ .temp = temp }, {})).draw(prng.random());
        try toks.append(x.gpa, tok);
        var cycles: u32 = 0;
        var t_draft: f64 = 0;
        var hist: [engine.block]u32 = @splat(0);
        while (toks.items.len - ids.len < n and !isEnd(tok)) {
            const pos: u32 = @intCast(toks.items.len - 1);
            var tree: engine.Tree = .chain(&.{tok});
            if (e.opt.draft) {
                const td = now();
                try e.propose(&.{.{ .seat = 0, .tok = tok, .pos = pos }});
                tree = try draft.grow(e, 0, toks.items, try lookup.find(x.gpa, toks.items), engine.block - 1, temp);
                t_draft += now() - td;
            }
            try e.verify(&.{.{ .seat = 0, .tree = &tree, .pos = pos, .pages = pages }});
            cycles += 1;
            var path: [engine.block]u8 = @splat(0);
            var k: usize = 1;
            while (true) : (k += 1) {
                tok = (try draft.dist(e.tokenRow(path[k - 1]), .{ .temp = temp }, {})).draw(prng.random());
                try toks.append(x.gpa, tok);
                if (isEnd(tok) or toks.items.len - ids.len == n) break;
                const row = tree.next(path[k - 1], tok) orelse break;
                path[k] = @intCast(row);
            }
            try e.commit(0, 1, path[0..k]);
            hist[k - 1] += 1;
        }
        const t2 = now();
        for (toks.items[ids.len..], 0..) |t, i| try x.out.print("{s}{d}", .{ if (i == 0) "" else ", ", t });
        try x.out.writeAll("]");
        const made: f64 = @floatFromInt(toks.items.len - ids.len - 1);
        const cy: f64 = @floatFromInt(@max(cycles, 1));
        std.debug.print("prompt {d}: {d} tokens in {d:.2} s; {d:.1} tok/s, {d:.2} tokens per cycle of {d:.2} ms (draft {d:.2}); accepted {any}\n", .{ pi, ids.len, t1 - t0, made / (t2 - t1), made / cy, (t2 - t1) / cy * 1e3, t_draft / cy * 1e3, hist });
    }
    try x.out.writeAll("]\n");
    return true;
}

/// What the model and the draft say at each token of a sampled text, to compare ways of drafting without the GPU.
fn trace(x: Ctx) !bool {
    const n = try x.int("-n", 256);
    const text = try readStdin(x.gpa);
    defer x.gpa.free(text);
    const prompts = try std.json.parseFromSlice([][]u32, x.gpa, text, .{});
    defer prompts.deinit();
    const e = try x.load(.{ .ctx = try x.int("--ctx", 32768) });
    defer e.deinit();
    const pages = try identity(x.gpa, e);
    defer x.gpa.free(pages);
    var prng: std.Random.DefaultPrng = .init(try x.int("--seed", 1));
    const tr = try x.gpa.create(draft.Trace);
    defer x.gpa.destroy(tr);
    for (prompts.value, 0..) |ids, pi| {
        try e.prefill(ids, 0, pages, 1);
        var p = try draft.dist(e.tokenRow(0), .{}, {});
        var tok = p.draw(prng.random());
        for (0..n) |i| {
            const pos: u32 = @intCast(ids.len + i);
            try e.propose(&.{.{ .seat = 0, .tok = tok, .pos = pos }});
            try draft.fillTrace(e, tok, tr);
            try e.verify(&.{.{ .seat = 0, .tree = &.chain(&.{tok}), .pos = pos, .pages = pages }});
            p = try draft.dist(e.tokenRow(0), .{}, {});
            tok = p.draw(prng.random());
            tr.prompt = @intCast(pi);
            tr.next = tok;
            tr.n = @intCast(p.n);
            for (&tr.p, 0..) |*d, k| d.* = if (k < p.n) .{ .id = p.c[k].id, .v = @floatCast(p.c[k].v / p.sum) } else .{ .id = 0, .v = 0 };
            try x.out.writeAll(std.mem.asBytes(tr));
            if (isEnd(tok)) break;
        }
        std.debug.print("prompt {d}: {d} tokens\n", .{ pi, ids.len });
    }
    return true;
}

fn tokenize(x: Ctx) !bool {
    var f = try gguf.File.open(x.gpa, x.opt("--model") orelse return error.MissingModel);
    defer f.close(x.gpa);
    var t = try tokenizer.Tokenizer.init(x.gpa, &f);
    defer t.deinit();
    const text = try readStdin(x.gpa);
    defer x.gpa.free(text);
    var ids: std.ArrayList(u32) = .empty;
    defer ids.deinit(x.gpa);
    try t.encode(x.gpa, text, !x.has("--no-special"), &ids);
    for (ids.items, 0..) |id, i| try x.out.print("{s}{d}", .{ if (i == 0) "[" else ", ", id });
    try x.out.writeAll(if (ids.items.len == 0) "[]\n" else "]\n");
    return true;
}

fn render(x: Ctx) !bool {
    var arena: std.heap.ArenaAllocator = .init(x.gpa);
    defer arena.deinit();
    const r = try api.Request.parse(arena.allocator(), try readStdin(arena.allocator()));
    const s = try arena.allocator().dupe(u8, try r.prompt(arena.allocator()));
    std.mem.replaceScalar(u8, s, chat.mark, ' '); // as the model's own template writes it
    try x.out.writeAll(s);
    return true;
}

const KldSum = struct { kld: f64 = 0, same: u32 = 0, n: u32 = 0, nll: f64 = 0, nll_base: f64 = 0 };

/// The log-probabilities of a row of logits; returns the likeliest token.
fn logProbs(raw: []const f32, l: *[engine.n_vocab]f32) u32 {
    const W = vm.W;
    const top = draft.argmax(raw);
    const max: vm.V = @splat(engine.cap(raw[top]));
    var sum: f64 = 0;
    var i: usize = 0;
    while (i < l.len) : (i += W) {
        const v = engine.capV(raw[i..][0..W].*) - max;
        l[i..][0..W].* = v;
        sum += @reduce(.Add, vm.exp(v));
    }
    const lse: f32 = @floatCast(@log(sum));
    for (l) |*x| x.* -= lse;
    return top;
}

/// KLD between two rows of log-probabilities; the tokens to which `p` gives less than e^-16 do not count.
fn divergence(p: *const [engine.n_vocab]f32, q: *const [engine.n_vocab]f32) f64 {
    const W = vm.W;
    var k: f64 = 0;
    var i: usize = 0;
    while (i < p.len) : (i += W) {
        const a: vm.V = p[i..][0..W].*;
        const b: vm.V = q[i..][0..W].*;
        k += @reduce(.Add, @select(f32, a > @as(vm.V, @splat(-16)), vm.exp(a) * (a - b), @as(vm.V, @splat(0))));
    }
    return k;
}

fn kldRow(raw: []const f32, base: []const u16, tok: u32, r: *KldSum) void {
    const scale: f32 = @bitCast(@as(u32, base[0]) | @as(u32, base[1]) << 16);
    const low: f32 = @bitCast(@as(u32, base[2]) | @as(u32, base[3]) << 16);
    var p: [engine.n_vocab]f32 = undefined;
    var q: [engine.n_vocab]f32 = undefined;
    for (&p, base[4..][0..engine.n_vocab]) |*x, b| x.* = scale * @as(f32, @floatFromInt(b)) + low;
    r.same += @intFromBool(logProbs(raw, &q) == draft.argmax(&p));
    r.kld += divergence(&p, &q);
    r.n += 1;
    r.nll -= q[tok];
    r.nll_base -= p[tok];
}

fn readAt(fd: c_int, buf: []u8, at: u64) !void {
    var done: usize = 0;
    while (done < buf.len) {
        const n = c.pread(fd, buf[done..].ptr, buf.len - done, @intCast(at + done));
        if (n <= 0) return error.BaseRead;
        done += @intCast(n);
    }
}

fn kld(x: Ctx) !bool {
    const path = x.opt("--base") orelse return error.MissingBase;
    const fd = c.open(path, c.O_RDONLY);
    if (fd < 0) return error.CannotOpen;
    defer _ = c.close(fd);
    var hd: [20]u8 = undefined;
    try readAt(fd, &hd, 0);
    if (!std.mem.eql(u8, hd[0..8], "_logits_")) return error.NotLogits;
    const n_ctx = std.mem.readInt(u32, hd[8..12], .little);
    if (std.mem.readInt(u32, hd[12..16], .little) != engine.n_vocab) return error.OtherVocabulary;
    const chunks = std.mem.readInt(u32, hd[16..20], .little);
    const n_chunk = @min(chunks, try x.int("--chunks", chunks));
    const first = n_ctx / 2;
    const rows = n_ctx - 1 - first;
    const data = 20 + @as(u64, n_ctx) * chunks * 4;

    const e = try x.load(.{ .ctx = n_ctx, .full = engine.max_batch, .draft = false });
    defer e.deinit();
    const pages = try identity(x.gpa, e);
    defer x.gpa.free(pages);
    const toks = try x.gpa.alloc(u32, n_ctx);
    defer x.gpa.free(toks);
    // the second half of each chunk through the decode kernels, 16 tokens at a time; --tree: 8, each next to a wrong one
    const wrong = x.has("--tree");
    const step = wrong or x.has("--decode");
    var total: KldSum = .{};
    for (0..n_chunk) |ch| {
        try readAt(fd, std.mem.sliceAsBytes(toks), 20 + ch * n_ctx * 4);
        toks[0] = tokenizer.begin_of_text; // llama-perplexity starts every chunk with it
        const t0 = now();
        try e.prefill(toks[0..first], 0, pages, 0);
        var at: u32 = first;
        while (at < n_ctx) {
            const n = @min(@as(u32, if (wrong) engine.block / 2 else if (step) engine.block else engine.max_batch), n_ctx - at);
            if (step) {
                var t: engine.Tree = .{};
                var right: [engine.block]u8 = undefined;
                for (toks[at..][0..n], 0..) |id, i| {
                    const parent = if (i == 0) 0 else right[i - 1];
                    if (wrong and i > 0) t.add(id ^ 1, parent);
                    right[i] = @intCast(t.n);
                    t.add(id, parent);
                }
                try e.verify(&.{.{ .seat = 0, .tree = &t, .pos = at, .pages = pages }});
                try e.commit(0, 1, right[0..n]);
            } else try e.prefill(toks[at..][0..n], at, pages, n);
            {
                const Work = struct {
                    e: *const Engine,
                    fd: c_int,
                    data: u64, // of this chunk
                    toks: []const u32,
                    at: u32,
                    first: u32,
                    n: u32,
                    apart: u32, // rows from a token to the next
                    next: std.atomic.Value(u32) = .init(0),
                    sums: [8]KldSum = @splat(.{}),

                    fn go(w: *@This(), t: usize) void {
                        var base: [engine.n_vocab + 4]u16 = undefined;
                        while (true) {
                            const i = w.next.fetchAdd(1, .monotonic);
                            if (i >= w.n or w.at + i + 1 >= w.toks.len) return;
                            readAt(w.fd, std.mem.sliceAsBytes(&base), w.data + @as(u64, w.at + i - w.first) * @sizeOf(@TypeOf(base))) catch return;
                            kldRow(w.e.logits(i * w.apart), &base, w.toks[w.at + i + 1], &w.sums[t]);
                        }
                    }
                };
                var w = Work{ .e = e, .fd = fd, .data = data + ch * rows * (engine.n_vocab + 4) * 2, .toks = toks, .at = at, .first = first, .n = n, .apart = if (wrong) 2 else 1 };
                var th: [8]std.Thread = undefined;
                for (&th, 0..) |*t, i| t.* = try std.Thread.spawn(.{}, Work.go, .{ &w, i });
                for (th) |t| t.join();
                for (w.sums) |s| {
                    total.kld += s.kld;
                    total.same += s.same;
                    total.n += s.n;
                    total.nll += s.nll;
                    total.nll_base += s.nll_base;
                }
            }
            at += n;
        }
        const f: f64 = @floatFromInt(total.n);
        std.debug.print("chunk {d}: mean KLD {d:.5}, same top-1 {d:.2} %, PPL {d:.4} (reference {d:.4}), {d:.1} s\n", .{ ch + 1, total.kld / f, @as(f64, @floatFromInt(total.same)) / f * 100, @exp(total.nll / f), @exp(total.nll_base / f), now() - t0 });
    }
    if (total.n != n_chunk * rows) return error.BaseRead;
    const f: f64 = @floatFromInt(total.n);
    try x.out.print("mean KLD {d:.5}, top-1 {d:.2}\n", .{ total.kld / f, @as(f64, @floatFromInt(total.same)) / f * 100 });
    return true;
}

/// What the 4-bit cache loses against f16 at the end of each text of stdin, over its last 512 tokens.
fn kvloss(x: Ctx) !bool {
    const text = try readStdin(x.gpa);
    defer x.gpa.free(text);
    const prompts = try std.json.parseFromSlice([][]u32, x.gpa, text, .{});
    defer prompts.deinit();
    const n = engine.max_batch;
    const rows = try x.gpa.alloc(f32, prompts.value.len * n * engine.n_vocab);
    defer x.gpa.free(rows);
    const q = try x.gpa.create([engine.n_vocab]f32);
    defer x.gpa.destroy(q);
    for ([_]engine.KvFmt{ .f16, .k6v4 }) |kv| {
        const e = try x.load(.{ .ctx = try x.int("--ctx", 66048), .full = n, .draft = false, .kv = kv });
        defer e.deinit();
        const pages = try identity(x.gpa, e);
        defer x.gpa.free(pages);
        for (prompts.value, 0..) |ids, i| {
            const first: u32 = @intCast(ids.len - n);
            try e.prefill(ids[0..first], 0, pages, 0);
            try e.prefill(ids[first..], first, pages, n);
            var kl: f64 = 0;
            var same: u32 = 0;
            for (0..n) |r| {
                const p = rows[(i * n + r) * engine.n_vocab ..][0..engine.n_vocab];
                if (kv == .f16) {
                    _ = logProbs(e.logits(r), p);
                    continue;
                }
                const top = logProbs(e.logits(r), q);
                kl += divergence(p, q);
                same += @intFromBool(top == draft.argmax(p));
            }
            if (kv == .k6v4) try x.out.print("{d} tokens: mean KLD {d:.5}, same top-1 {d:.2} %\n", .{ ids.len, kl / n, @as(f64, @floatFromInt(same)) / n * 100 });
        }
    }
    return true;
}

/// Every matrix format through its kernels, against products computed on the CPU.
fn mmtest(x: Ctx) !bool {
    const e = try x.load(.{ .ctx = 4096 });
    defer e.deinit();
    return @import("selftest.zig").run(e, x.out);
}

/// GPU time per kernel, summed over a verify pass and over a draft pass.
fn prof(x: Ctx) !bool {
    const fill = try x.int("--fill", 4096);
    const n = try x.int("-n", 8);
    const e = try x.load(.{ .ctx = @max(fill + 1024, if (x.has("--shared")) fill + 40960 else 8192) });
    defer e.deinit();
    const pages = try identity(x.gpa, e);
    defer x.gpa.free(pages);
    const toks = try x.gpa.alloc(u32, fill);
    defer x.gpa.free(toks);
    for (toks, 0..) |*t, i| t.* = @intCast(1000 + (i * 7919) % 100000);
    const t0 = now();
    if (!x.has("--fake")) { // the times do not depend on what the cache holds
        try e.prefill(toks, 0, pages, 1);
        try x.out.print("prefill: {d} tokens, {d:.0} tok/s\n", .{ fill, @as(f64, @floatFromInt(fill)) / (now() - t0) });
    }
    const tree: engine.Tree = .chain(toks[0..n]);
    const both = [2]engine.Pass{ .{ .seat = 0, .tree = &tree, .pos = fill, .pages = pages }, .{ .seat = 1, .tree = &tree, .pos = fill, .pages = pages } };
    const passes = both[0..if (x.has("--shared")) 2 else 1];
    const asks = ([2]engine.Ask{ .{ .seat = 0, .tok = toks[0], .pos = fill }, .{ .seat = 1, .tok = toks[0], .pos = fill } })[0..passes.len];
    var t: [2]f64 = undefined;
    for (0..2) |k| {
        var best: f64 = 1e9;
        for (0..20) |_| {
            const a = now();
            if (k == 0) try e.verify(passes) else if (e.opt.draft) try e.propose(asks);
            best = @min(best, now() - a);
        }
        t[k] = best * 1e3;
    }
    try x.out.print("verify of {d}: {d:.2} ms; draft: {d:.2} ms (best of 20, wall clock)\n", .{ n, t[0], t[1] });
    vk.prof_on = true;
    if (x.has("--prefill")) {
        try e.prefill(toks[0..@min(fill, engine.max_batch)], fill - engine.max_batch, pages, 1);
        try report(x, "prefill batch");
    }
    e.forget();
    try e.verify(passes);
    try e.verify(passes);
    try report(x, "verify");
    if (e.opt.draft) {
        try e.propose(asks);
        try report(x, "draft");
    }
    return true;
}

fn report(x: Ctx, what: []const u8) !void {
    var ns: [8192]f64 = undefined;
    const n = try vk.profRead(&ns);
    const Sum = struct { tag: []const u8, us: f64 = 0, k: u32 = 0 };
    var s: [64]Sum = undefined;
    var m: usize = 0;
    var total: f64 = 0;
    for (1..n) |i| {
        const j = for (s[0..m], 0..) |v, j| {
            if (std.mem.eql(u8, v.tag, vk.prof_tag[i])) break j;
        } else blk: {
            s[m] = .{ .tag = vk.prof_tag[i] };
            m += 1;
            break :blk m - 1;
        };
        s[j].us += ns[i] / 1e3;
        s[j].k += 1;
        total += ns[i] / 1e3;
    }
    std.mem.sort(Sum, s[0..m], {}, struct {
        fn lt(_: void, a: Sum, b: Sum) bool {
            return a.us > b.us;
        }
    }.lt);
    try x.out.print("{s}: {d:.0} us\n", .{ what, total });
    for (s[0..m]) |v| try x.out.print("  {s:<14} {d:>7.0} us  {d:>5.1} %  {d:>4} x {d:.1}\n", .{ v.tag, v.us, v.us / total * 100, v.k, v.us / @as(f64, @floatFromInt(v.k)) });
}
