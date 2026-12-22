//! dequantize_row_* of llama.cpp 80d05b1, ggml/src/ggml-quants.c (MIT), line by line: for the rows of token_embd, and as
//! the reference of the matrix kernels.
const std = @import("std");
const gguf = @import("gguf.zig");
const iq = @import("iq_tables.zig");
const tab = iq.words;

fn h2f(b: []const u8, o: usize) f32 {
    return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, b[o..][0..2], .little))));
}
fn grid8(off: usize, i: usize, j: usize) u8 {
    const w = tab[off + 2 * i + j / 4];
    return @truncate(w >> @intCast(8 * (j % 4)));
}
fn grid4(off: usize, i: usize, j: usize) u8 {
    return @truncate(tab[off + i] >> @intCast(8 * j));
}
/// Seven signs and the eighth, which makes their count even.
fn ksigns(i: u8) u8 {
    return i | @as(u8, @popCount(i) & 1) << 7;
}
fn sgn(s: u8, j: usize) f32 {
    return if (s & (@as(u8, 1) << @intCast(j)) != 0) -1.0 else 1.0;
}

fn scaleMinK4(j: usize, q: []const u8) [2]u8 {
    if (j < 4) return .{ q[j] & 63, q[j + 4] & 63 };
    return .{ (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4) };
}

/// Row `row` of the tensor (bytes of one row in `src`) to f32.
pub fn row(t: gguf.Type, src: []const u8, y: []f32) !void {
    const n = y.len;
    switch (t) {
        .f32 => for (0..n) |i| {
            y[i] = @bitCast(std.mem.readInt(u32, src[4 * i ..][0..4], .little));
        },
        .bf16 => for (0..n) |i| {
            y[i] = @bitCast(@as(u32, std.mem.readInt(u16, src[2 * i ..][0..2], .little)) << 16);
        },
        .q4_k, .q5_k => for (0..n / 256) |i| {
            const bs: usize = if (t == .q4_k) 144 else 176;
            const x = src[i * bs ..];
            const d = h2f(x, 0);
            const min = h2f(x, 2);
            const scales = x[4..16];
            const qh = x[16..48];
            var ql: []const u8 = if (t == .q4_k) x[16..] else x[48..];
            var yo: []f32 = y[i * 256 ..];
            var is: usize = 0;
            var m_lo: u8 = 1;
            var m_hi: u8 = 2;
            var jj: usize = 0;
            while (jj < 256) : (jj += 64) {
                const a = scaleMinK4(is, scales);
                const b2 = scaleMinK4(is + 1, scales);
                const d1 = d * @as(f32, @floatFromInt(a[0]));
                const m1 = min * @as(f32, @floatFromInt(a[1]));
                const d2 = d * @as(f32, @floatFromInt(b2[0]));
                const m2 = min * @as(f32, @floatFromInt(b2[1]));
                for (0..32) |l| {
                    const hi1: u8 = if (t == .q5_k and qh[l] & m_lo != 0) 16 else 0;
                    yo[l] = d1 * @as(f32, @floatFromInt((ql[l] & 0xF) + hi1)) - m1;
                }
                for (0..32) |l| {
                    const hi2: u8 = if (t == .q5_k and qh[l] & m_hi != 0) 16 else 0;
                    yo[32 + l] = d2 * @as(f32, @floatFromInt((ql[l] >> 4) + hi2)) - m2;
                }
                yo = yo[64..];
                ql = ql[32..];
                is += 2;
                m_lo <<= 2;
                m_hi <<= 2;
            }
        },
        .iq2_s => for (0..n / 256) |i| {
            const x = src[i * 82 ..];
            const d = h2f(x, 0);
            for (0..8) |ib| {
                const sc = x[74 + ib];
                const db = [2]f32{ d * (0.5 + @as(f32, @floatFromInt(sc & 0xf))) * 0.25, d * (0.5 + @as(f32, @floatFromInt(sc >> 4))) * 0.25 };
                const qh: u32 = x[66 + ib];
                for (0..4) |l| {
                    const gi: usize = x[2 + 4 * ib + l] | ((qh << @intCast(8 - 2 * l)) & 0x300);
                    const signs = x[34 + 4 * ib + l];
                    for (0..8) |j| y[i * 256 + ib * 32 + l * 8 + j] = db[l / 2] * @as(f32, @floatFromInt(grid8(iq.iq2_s, gi, j))) * sgn(signs, j);
                }
            }
        },
        .iq3_xxs => for (0..n / 256) |i| {
            const x = src[i * 98 ..];
            const d = h2f(x, 0);
            for (0..8) |ib| {
                const aux = std.mem.readInt(u32, x[66 + 4 * ib ..][0..4], .little);
                const db = d * (0.5 + @as(f32, @floatFromInt(aux >> 28))) * 0.5;
                for (0..4) |l| {
                    const signs = ksigns(@truncate(aux >> @intCast(7 * l) & 127));
                    const g1 = x[2 + 8 * ib + 2 * l];
                    const g2 = x[2 + 8 * ib + 2 * l + 1];
                    for (0..4) |j| {
                        y[i * 256 + ib * 32 + l * 8 + j] = db * @as(f32, @floatFromInt(grid4(iq.iq3_xxs, g1, j))) * sgn(signs, j);
                        y[i * 256 + ib * 32 + l * 8 + 4 + j] = db * @as(f32, @floatFromInt(grid4(iq.iq3_xxs, g2, j))) * sgn(signs, j + 4);
                    }
                }
            }
        },
        .iq3_s => for (0..n / 256) |i| {
            const x = src[i * 110 ..];
            const d = h2f(x, 0);
            var ib: usize = 0;
            while (ib < 8) : (ib += 2) {
                const db1 = d * @as(f32, @floatFromInt(1 + 2 * @as(u32, x[106 + ib / 2] & 0xf)));
                const db2 = d * @as(f32, @floatFromInt(1 + 2 * @as(u32, x[106 + ib / 2] >> 4)));
                for (0..2) |half| {
                    const k = ib + half;
                    const qh: u32 = x[66 + k];
                    const db = if (half == 0) db1 else db2;
                    for (0..4) |l| {
                        const signs = x[74 + 4 * k + l];
                        const g1: usize = x[2 + 8 * k + 2 * l] | ((qh << @intCast(8 - 2 * l)) & 256);
                        const g2: usize = x[2 + 8 * k + 2 * l + 1] | ((qh << @intCast(7 - 2 * l)) & 256);
                        for (0..4) |j| {
                            y[i * 256 + k * 32 + l * 8 + j] = db * @as(f32, @floatFromInt(grid4(iq.iq3_s, g1, j))) * sgn(signs, j);
                            y[i * 256 + k * 32 + l * 8 + 4 + j] = db * @as(f32, @floatFromInt(grid4(iq.iq3_s, g2, j))) * sgn(signs, j + 4);
                        }
                    }
                }
            }
        },
        else => return error.UnsupportedType,
    }
}
