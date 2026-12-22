//! Sampling, and the tree of tokens to verify. Every token is drawn from the model's own distribution: the tree only
//! decides whether the pass already has what comes after it.
const std = @import("std");
const engine = @import("engine.zig");

pub const Cand = struct { id: u32, v: f32 }; // v: a logit, and then a weight
pub const max_cand = 64;
const n_cand = 32; // of the draft, per hole

pub const Sampling = struct { temp: f32 = 1, top_p: f32 = 0.95, top_k: u32 = 64 };

/// A short distribution: weights in `v`, `sum` their total, best first.
pub const Dist = struct {
    c: [max_cand]Cand = undefined,
    n: usize = 0,
    sum: f64 = 0,

    pub fn draw(d: *const Dist, rng: std.Random) u32 {
        var u = rng.float(f64) * d.sum;
        var last = d.c[0].id;
        for (d.c[0..d.n]) |x| {
            if (x.v <= 0) continue;
            last = x.id;
            u -= x.v;
            if (u < 0) break;
        }
        return last;
    }

    /// Weights from logits, at a temperature.
    fn soften(d: *Dist, top: f32, temp: f32) void {
        d.sum = 0;
        for (d.c[0..d.n]) |*x| {
            x.v = @exp((x.v - top) / temp);
            d.sum += x.v;
        }
    }

    fn only(id: u32) Dist {
        var d = Dist{ .n = 1, .sum = 1 };
        d.c[0] = .{ .id = id, .v = 1 };
        return d;
    }
};

/// The K largest values, best first; ties go to the lower id.
pub fn topK(comptime K: usize, v: []const f32) [K]Cand {
    const W = 16;
    const V = @Vector(W, f32);
    var b: [K]Cand = @splat(.{ .id = 0, .v = -std.math.inf(f32) });
    var i: usize = 0;
    while (i < v.len) : (i += W) {
        const x: V = v[i..][0..W].*;
        if (!@reduce(.Or, x > @as(V, @splat(b[K - 1].v)))) continue;
        for (v[i..][0..W], i..) |y, id| if (y > b[K - 1].v) {
            var k: usize = K - 1;
            while (k > 0 and b[k - 1].v < y) : (k -= 1) b[k] = b[k - 1];
            b[k] = .{ .id = @intCast(id), .v = y };
        };
    }
    return b;
}

pub fn argmax(v: []const f32) u32 {
    return topK(1, v)[0].id;
}

/// The K largest logits of a row, best first.
fn largest(comptime K: usize, r: engine.Row) ![K]Cand {
    comptime std.debug.assert(K <= engine.top_k);
    const l = r.entries() orelse return topK(K, try r.whole());
    var b: [K]Cand = @splat(.{ .id = 0, .v = -std.math.inf(f32) });
    for (l) |x| {
        const w = b[K - 1];
        if (x.v < w.v or (x.v == w.v and x.id > w.id)) continue;
        var k: usize = K - 1;
        while (k > 0 and (b[k - 1].v < x.v or (b[k - 1].v == x.v and b[k - 1].id > x.id))) : (k -= 1) b[k] = b[k - 1];
        b[k] = .{ .id = x.id, .v = x.v };
    }
    return b;
}

/// Temperature, then top-k, then top-p. `allow.f(id)`, if there is one, says which tokens may come next.
pub fn dist(row: engine.Row, sp: Sampling, allow: anytype) !Dist {
    var d = Dist{ .n = 0 };
    for (try largest(max_cand, row)) |x| if (@TypeOf(allow) == void or allow.f(x.id)) {
        d.c[d.n] = .{ .id = x.id, .v = engine.cap(x.v) };
        d.n += 1;
    };
    if (@TypeOf(allow) != void and d.n == 0) {
        for (try row.whole(), 0..) |v, id| if ((d.n == 0 or v > d.c[0].v) and allow.f(@intCast(id))) {
            d.c[0] = .{ .id = @intCast(id), .v = v };
            d.n = 1;
        };
        if (d.n == 0) return error.NothingAllowed; // a schema that no text meets
    }
    if (sp.temp <= 0) return .only(d.c[0].id);
    if (sp.top_k > 0) d.n = @min(d.n, sp.top_k);
    d.soften(d.c[0].v, sp.temp);
    var cum: f64 = 0;
    for (d.c[0..d.n], 1..) |x, k| {
        cum += x.v;
        if (cum >= sp.top_p * d.sum) {
            d.n = k;
            d.sum = cum;
            break;
        }
    }
    return d;
}

fn bf16Row(table: []const u8, id: u32) @Vector(engine.rank, f32) {
    const w: *align(1) const [engine.rank]u16 = @ptrCast(table[id * engine.rank * 2 ..][0 .. engine.rank * 2]);
    const wide: @Vector(engine.rank, u32) = @as(@Vector(engine.rank, u16), w.*);
    return @bitCast(wide << @splat(16));
}

/// Where the last tokens of a text appeared before in it.
pub const Lookup = struct {
    last: []u32 = &.{}, // by hash of three tokens: where the one after them is
    n: usize = key, // the ends below this one are in
    const key = 3;
    const longest = 32;

    pub fn deinit(l: *Lookup, gpa: std.mem.Allocator) void {
        gpa.free(l.last);
    }

    fn slot(l: *const Lookup, t: *const [key]u32) *u32 {
        const h = std.hash.int(@as(u64, t[0]) << 40 ^ @as(u64, t[1]) << 20 ^ t[2]);
        return &l.last[h % l.last.len];
    }

    const Hit = struct { at: usize = 0, len: usize = 0 };

    /// How many tokens before the end of `toks` were already together, and what followed them.
    pub fn find(l: *Lookup, gpa: std.mem.Allocator, toks: []const u32) !Hit {
        if (l.last.len == 0) {
            l.last = try gpa.alloc(u32, 1 << 18);
            @memset(l.last, 0);
        }
        while (l.n < toks.len) : (l.n += 1) l.slot(toks[l.n - key ..][0..key]).* = @intCast(l.n);
        if (toks.len < key) return .{};
        const at = l.slot(toks[toks.len - key ..][0..key]).*;
        var len: usize = 0;
        while (len < @min(at, longest) and toks[at - 1 - len] == toks[toks.len - 1 - len]) len += 1;
        return if (len < key) .{} else .{ .at = at, .len = len };
    }
};

/// The draft is surer than it should be: its distributions go at this temperature, the best in traces of `edith trace`.
const doubt = 1.3;

/// The `n` tokens most likely to come, going by the draft's rows from `at` on and by what followed `hit` in the text. At
/// temperature 0 it is a chain: the sums keep their order, and the output is the same as without a draft.
pub fn grow(e: *engine.Engine, at_row: usize, toks: []const u32, hit: Lookup.Hit, n: usize, temp: f32) !engine.Tree {
    const Node = struct { tok: u32, parent: usize, depth: usize, p: f64, copy: bool };
    const holes = engine.block - 1;
    var pool: [(holes + 1) * (n_cand + 1)]Node = undefined; // seen by the tree but not in it
    var n_pool: usize = 0;
    var in: [engine.block]Node = undefined;
    in[0] = .{ .tok = toks[toks.len - 1], .parent = 0, .depth = 0, .p = 1, .copy = hit.len > 0 };
    var cands: [holes][n_cand]Cand = undefined;
    var ready: usize = 0;
    var size: usize = 1;
    while (true) {
        const from = in[size - 1];
        if (from.depth < holes) {
            const i = from.depth;
            if (i == ready) {
                cands[i] = try largest(n_cand, e.draftRow(at_row + i + 1));
                ready += 1;
            }
            const h: @Vector(engine.rank, f32) = e.draftState(at_row + i + 1).*;
            const a = bf16Row(e.sel_prev, from.tok) * h;
            var d = Dist{ .n = n_cand };
            var top: f32 = -std.math.inf(f32);
            for (cands[i], d.c[0..n_cand]) |x, *y| {
                y.* = .{ .id = x.id, .v = x.v + @reduce(.Add, a * bf16Row(e.sel_next, x.id)) };
                top = @max(top, y.v);
            }
            d.soften(top, doubt * if (temp > 0) temp else 1);
            const copied: ?u32 = if (from.copy and hit.at + i < toks.len) toks[hit.at + i] else null;
            const trust: f64 = if (copied == null) 0 else @as(f64, @floatFromInt(hit.len)) / @as(f64, @floatFromInt(hit.len + 4));
            const first = n_pool;
            for (d.c[0..n_cand]) |x| {
                pool[n_pool] = .{ .tok = x.id, .parent = size - 1, .depth = i + 1, .p = from.p * (1 - trust) * x.v / d.sum, .copy = false };
                n_pool += 1;
            }
            if (copied) |t| {
                const k = for (pool[first..n_pool], first..) |x, k| {
                    if (x.tok == t) break k;
                } else blk: {
                    pool[n_pool] = .{ .tok = t, .parent = size - 1, .depth = i + 1, .p = 0, .copy = false };
                    n_pool += 1;
                    break :blk n_pool - 1;
                };
                pool[k].p += from.p * trust;
                pool[k].copy = true;
            }
            if (temp <= 0) {
                pool[0] = pool[first + likeliest(Node, pool[first..n_pool])];
                n_pool = 1;
            }
        }
        if (size > n or n_pool == 0) break;
        const b = likeliest(Node, pool[0..n_pool]);
        in[size] = pool[b];
        n_pool -= 1;
        pool[b] = pool[n_pool];
        size += 1;
    }
    // the likeliest way first: its rows are then already in their places of the cache
    var t = engine.Tree{};
    t.add(in[0].tok, 0);
    var row: [engine.block]usize = undefined;
    var done: [engine.block]bool = @splat(false);
    row[0] = 0;
    var at: usize = 0;
    while (t.n < size) {
        at = for (at + 1..size) |k| {
            if (!done[k] and in[k].parent == at) break k;
        } else {
            at = in[at].parent;
            continue;
        };
        done[at] = true;
        row[at] = t.n;
        t.add(in[at].tok, row[in[at].parent]);
    }
    return t;
}

fn likeliest(comptime Node: type, l: []const Node) usize {
    var b: usize = 0;
    for (l, 0..) |x, i| if (x.p > l[b].p) {
        b = i;
    };
    return b;
}

/// What `trace` writes for a position: the next token and its distribution, the candidates of each hole and how much
/// each one gains after each candidate of the hole before (after the last token, in the first row of the first hole).
pub const Trace = extern struct {
    prompt: u32,
    next: u32,
    n: u32,
    p: [max_cand]extern struct { id: u32, v: f32 },
    id: [engine.block - 1][n_cand]u32,
    v: [engine.block - 1][n_cand]f32,
    gain: [engine.block - 1][n_cand][n_cand]f32,
};

pub fn fillTrace(e: *engine.Engine, tok: u32, t: *Trace) !void {
    for (0..engine.block - 1) |i| {
        for (try largest(n_cand, e.draftRow(i + 1)), &t.id[i], &t.v[i]) |x, *id, *v| {
            id.* = x.id;
            v.* = x.v;
        }
        const h: @Vector(engine.rank, f32) = e.draftState(i + 1).*;
        for (&t.gain[i], 0..) |*row, k| {
            const a = bf16Row(e.sel_prev, if (i == 0) tok else t.id[i - 1][k]) * h;
            for (row, t.id[i]) |*g, id| g.* = @reduce(.Add, a * bf16Row(e.sel_next, id));
        }
    }
}

test topK {
    var v: [64]f32 = undefined;
    for (&v, 0..) |*x, i| x.* = @floatFromInt((i * 37) % 64);
    const t = topK(3, &v);
    try std.testing.expectEqual(@as(f32, 63), t[0].v);
    try std.testing.expectEqual(@as(f32, 61), t[2].v);
}

test Lookup {
    const gpa = std.testing.allocator;
    var l: Lookup = .{};
    defer l.deinit(gpa);
    const t = [_]u32{ 5, 1, 2, 3, 4, 9, 8, 1, 2, 3, 4 };
    try std.testing.expectEqual(0, (try l.find(gpa, t[0..2])).len);
    try std.testing.expectEqual(0, (try l.find(gpa, t[0..9])).len);
    const h = try l.find(gpa, &t);
    try std.testing.expectEqual(4, h.len);
    try std.testing.expectEqual(9, t[h.at]);
}

test dist {
    // raw logits whose capped values are ln of 5, 3, 1 and 1: shares of 0.5, 0.3, 0.1 and 0.1
    var list: [9]u32 = undefined;
    list[0] = 4;
    for ([_]f32{ 5, 3, 1, 1 }, 0..) |w, i| {
        list[1 + 2 * i] = @intCast(i);
        list[2 + 2 * i] = @bitCast(std.math.atanh(@log(w) / 20) * 20 / 0.1961161);
    }
    const row = engine.Row{ .e = undefined, .r = 0, .list = &list };
    var prng: std.Random.DefaultPrng = .init(1);
    for ([_]struct { Sampling, [4]f64 }{
        .{ .{ .top_p = 1 }, .{ 0.5, 0.3, 0.1, 0.1 } },
        .{ .{ .top_p = 0.7 }, .{ 0.625, 0.375, 0, 0 } },
        .{ .{ .top_p = 1, .top_k = 2 }, .{ 0.625, 0.375, 0, 0 } },
        .{ .{ .top_p = 1, .temp = 0.5 }, .{ 25.0 / 36.0, 9.0 / 36.0, 1.0 / 36.0, 1.0 / 36.0 } },
        .{ .{ .temp = 0 }, .{ 1, 0, 0, 0 } },
    }) |c| {
        var n: [4]f64 = @splat(0);
        for (0..20000) |_| n[(try dist(row, c[0], {})).draw(prng.random())] += 1.0 / 20000.0;
        for (n, c[1]) |got, want| try std.testing.expectApproxEqAbs(want, got, 0.015);
    }
}
