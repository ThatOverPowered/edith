//! The bits of the GGUF blocks in tiles of 16 rows x 256 columns (shaders/weights.glsl), so that each lane finds its
//! values together. No value changes and no byte is added; BF16 becomes F16.
const std = @import("std");
const gguf = @import("gguf.zig");
const iq = @import("iq_tables.zig");
const words = iq.words;

pub const Fmt = enum {
    q4_k,
    q5_k,
    iq3_s,
    iq3_xxs,
    iq2_s,
    f16,

    pub fn of(t: gguf.Type) !Fmt {
        return switch (t) {
            .q4_k => .q4_k,
            .q5_k => .q5_k,
            .iq3_s => .iq3_s,
            .iq3_xxs => .iq3_xxs,
            .iq2_s => .iq2_s,
            .bf16 => .f16,
            else => error.UnsupportedFormat,
        };
    }

    pub fn tileBytes(f: Fmt) usize {
        return 16 * f.blockBytes();
    }

    fn blockBytes(f: Fmt) usize {
        return switch (f) {
            .q4_k => 144,
            .q5_k => 176,
            .iq3_s => 110,
            .iq3_xxs => 98,
            .iq2_s => 82,
            .f16 => 512,
        };
    }
};

pub const max_tile = 8192;

/// The column of a block held by quarter lh of the lanes at step s, element i.
inline fn col(lh: usize, s: usize, i: usize) usize {
    return 16 * s + 8 * (lh & 1) + 4 * (lh >> 1) + i;
}

fn rd(comptime T: type, b: []const u8, o: usize) T {
    return std.mem.readInt(T, b[o..][0..@sizeOf(T)], .little);
}

fn put(comptime T: type, b: []u8, o: usize, v: T) void {
    std.mem.writeInt(T, b[o..][0..@sizeOf(T)], v, .little);
}

/// Packs 16 rows of one block of 256 columns: `src` starts at the block of the first row, rows are `row_bytes` apart.
pub fn packTile(f: Fmt, src: []const u8, row_bytes: usize, out: []u8) void {
    for (0..16) |row| {
        const b = src[row * row_bytes ..][0..f.blockBytes()];
        switch (f) {
            .q4_k, .q5_k => {
                const ql = if (f == .q4_k) b[16..] else b[48..];
                for (0..4) |lh| {
                    const lane = row + 16 * lh;
                    var q: [8]u32 = @splat(0);
                    var hb: [2]u32 = @splat(0);
                    for (0..16) |s| for (0..4) |i| {
                        const c = col(lh, s, i);
                        const l = c & 31;
                        const u = c >> 5; // 32-column group: even ones in the low nibbles
                        const nib: u32 = (ql[32 * (u >> 1) + l] >> @intCast(4 * (u & 1))) & 15;
                        q[s >> 1] |= nib << @intCast(4 * (2 * (s & 1) + (i >> 1)) + 16 * (i & 1));
                        if (f == .q5_k) hb[s >> 3] |= @as(u32, (b[16 + l] >> @intCast(u)) & 1) << @intCast(2 * (s & 7) + (i >> 1) + 16 * (i & 1));
                    };
                    for (q, 0..) |w, j| put(u32, out, lane * 32 + 4 * j, w);
                    if (f == .q5_k) for (hb, 0..) |w, j| put(u32, out, 2304 + lane * 8 + 4 * j, w);
                }
                const sc = b[4..16];
                var bits: u96 = 0;
                for (0..8) |u| {
                    const s: u96 = if (u < 4) sc[u] & 63 else (sc[u + 4] & 15) | ((sc[u - 4] >> 6) << 4);
                    const m: u96 = if (u < 4) sc[u + 4] & 63 else (sc[u + 4] >> 4) | ((sc[u] >> 6) << 4);
                    bits |= (s | (m << 6)) << @intCast(12 * u);
                }
                put(u32, out, 2048 + row * 16, rd(u32, b, 0));
                for (0..3) |i| put(u32, out, 2048 + row * 16 + 4 + 4 * i, @truncate(bits >> @intCast(32 * i)));
            },
            .iq3_s => {
                const qh = b[66..74];
                const sg = b[74..106];
                for (0..4) |lh| {
                    const lane = row + 16 * lh;
                    var hi: u16 = 0;
                    var signs: [2]u32 = @splat(0);
                    for (0..16) |s| {
                        const e = (16 * s + 8 * (lh & 1) + 4 * (lh >> 1)) / 4; // index of the group of 4 columns
                        out[lane * 16 + s] = b[2 + e];
                        hi |= @as(u16, (qh[e >> 3] >> @intCast(e & 7)) & 1) << @intCast(s);
                        for (0..4) |i| signs[s >> 3] |= signBit(sg, col(lh, s, i)) << @intCast(2 * (s & 7) + (i >> 1) + 16 * (i & 1));
                    }
                    for (signs, 0..) |w, j| put(u32, out, 1024 + lane * 8 + 4 * j, w);
                    put(u16, out, 1536 + 2 * lane, hi);
                }
                put(u32, out, 1664 + 4 * row, rd(u32, b, 106));
                put(u16, out, 1728 + 2 * row, rd(u16, b, 0));
            },
            .iq3_xxs => {
                for (0..4) |lh| for (0..16) |s| {
                    out[(row + 16 * lh) * 16 + s] = b[2 + (16 * s + 8 * (lh & 1) + 4 * (lh >> 1)) / 4];
                };
                @memcpy(out[1024 + 32 * row ..][0..32], b[66..98]);
                put(u16, out, 1536 + 2 * row, rd(u16, b, 0));
            },
            .iq2_s => {
                const sg = b[34..66];
                const qh = b[66..74];
                for (0..2) |k8| {
                    var hi: u32 = 0;
                    for (0..16) |s| {
                        const e = 2 * s + k8; // group of 8 columns
                        out[(row + 16 * k8) * 16 + s] = b[2 + e];
                        hi |= @as(u32, (qh[e >> 2] >> @intCast(2 * (e & 3))) & 3) << @intCast(2 * s);
                    }
                    put(u32, out, 1024 + 4 * (row + 16 * k8), hi);
                }
                for (0..4) |lh| {
                    var signs: [2]u32 = @splat(0);
                    for (0..16) |s| for (0..4) |i| {
                        signs[s >> 3] |= signBit(sg, col(lh, s, i)) << @intCast(2 * (s & 7) + (i >> 1) + 16 * (i & 1));
                    };
                    for (signs, 0..) |w, j| put(u32, out, 512 + (row + 16 * lh) * 8 + 4 * j, w);
                }
                @memcpy(out[1152 + 8 * row ..][0..8], b[74..82]);
                put(u16, out, 1280 + 2 * row, rd(u16, b, 0));
            },
            .f16 => for (0..4) |lh| for (0..16) |s| for (0..4) |i| {
                const v: f32 = @bitCast(@as(u32, rd(u16, b, 2 * col(lh, s, i))) << 16);
                put(u16, out, (row + 16 * lh) * 128 + s * 8 + 2 * i, @bitCast(@as(f16, @floatCast(v))));
            },
        }
    }
}

inline fn signBit(sg: []const u8, c: usize) u32 {
    return (sg[c >> 3] >> @intCast(c & 7)) & 1;
}

/// The grids of the IQ formats as f16 magnitudes, four per entry: iq3_xxs (256), iq3_s (512), iq2_s (1024 x 2 halves).
pub const grid_entries = 256 + 512 + 2048;
pub fn gridTable(out: []u8) void {
    for (0..grid_entries) |e| {
        const w = if (e < 256) words[iq.iq3_xxs + e] else if (e < 768) words[iq.iq3_s + e - 256] else words[iq.iq2_s + e - 768];
        for (0..4) |i| put(u16, out, 8 * e + 2 * i, @bitCast(@as(f16, @floatFromInt((w >> @intCast(8 * i)) & 255))));
    }
}
