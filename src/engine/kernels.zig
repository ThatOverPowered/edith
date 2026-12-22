//! The GPU kernels: name, source in shaders/ and defines. build.zig compiles them; engine.zig makes the pipelines.
const std = @import("std");

pub const Kernel = struct { name: []const u8, src: []const u8, defines: []const []const u8 = &.{} };

const fmts = [_][]const u8{ "Q4_K", "Q5_K", "IQ3_S", "IQ3_XXS", "IQ2_S", "F16" }; // the order of weights.Fmt

const tq_packed = "2u";
const cs_packed = "2u";
const ranges = "128";
pub const attn_ranges = number(ranges);
pub const attn_tq = number(tq_packed);
const pf_mm = "1";
const pf_gu = "1";
const rt_decode = "1u";
const rt_batch = "2u";
const gu_batch = "1u";
const nt_batch = "8u";

pub const list = blk: {
    @setEvalBranchQuota(10000);
    var l: []const Kernel = &.{
        .{ .name = "cm_layout", .src = "cm_layout" },
        .{ .name = "resid", .src = "resid" },
        .{ .name = "resid_conv", .src = "resid", .defines = &.{"-DCONV"} },
        .{ .name = "dconv", .src = "dconv" },
        .{ .name = "qnorm", .src = "qnorm", .defines = &.{"-DKV_F16"} },
        .{ .name = "kvw_f16", .src = "kvw", .defines = &.{"-DKV_F16"} },
        .{ .name = "kvw_k6v4", .src = "kvw", .defines = &.{"-DKV_K6V4"} },
        .{ .name = "attn_f16_1", .src = "attn", .defines = &.{ "-DKV_F16", "-DTREE", "-DTQ=1u" } },
        .{ .name = "attn_f16_4", .src = "attn", .defines = &.{ "-DKV_F16", "-DTQ=4u", "-DCS=1u" } },
        .{ .name = "attn_k6v4_1", .src = "attn", .defines = &.{ "-DKV_K6V4", "-DTREE", "-DTQ=" ++ tq_packed, "-DCS=" ++ cs_packed } },
        .{ .name = "attn_k6v4_4", .src = "attn", .defines = &.{ "-DKV_K6V4", "-DTQ=4u", "-DCS=1u" } },
        .{ .name = "attn_merge", .src = "attn_merge" },
        .{ .name = "topk_range", .src = "topk", .defines = &.{"-DSTAGE=0"} },
        .{ .name = "topk_hist", .src = "topk", .defines = &.{"-DSTAGE=1"} },
        .{ .name = "topk_pick", .src = "topk", .defines = &.{"-DSTAGE=2"} },
    };
    for (fmts) |f| {
        l = l ++ .{Kernel{ .name = "mm_" ++ f, .src = "mm", .defines = &.{ "-DFMT_" ++ f, "-DRT=" ++ rt_decode, "-DPF=" ++ pf_mm } }};
        l = l ++ .{Kernel{ .name = "mmgu_" ++ f, .src = "mm", .defines = &.{ "-DFMT_" ++ f, "-DGU", "-DRT=1u", "-DPF=" ++ pf_gu } }};
        // for two conversations at once
        l = l ++ .{Kernel{ .name = "mm2_" ++ f, .src = "mm", .defines = &.{ "-DFMT_" ++ f, "-DRT=" ++ rt_decode, "-DPF=" ++ pf_mm, "-DNT=2u" } }};
        l = l ++ .{Kernel{ .name = "mmgu2_" ++ f, .src = "mm", .defines = &.{ "-DFMT_" ++ f, "-DGU", "-DRT=1u", "-DPF=" ++ pf_gu, "-DNT=2u" } }};
        // for batches: more tokens share each decoded weight
        l = l ++ .{Kernel{ .name = "mmb_" ++ f, .src = "mmb", .defines = &.{ "-DFMT_" ++ f, "-DRT=" ++ rt_batch, "-DNT=" ++ nt_batch } }};
        l = l ++ .{Kernel{ .name = "mmgub_" ++ f, .src = "mmb", .defines = &.{ "-DFMT_" ++ f, "-DGU", "-DRT=" ++ gu_batch, "-DNT=" ++ nt_batch } }};
    }
    break :blk l;
};

pub const decode_rt = number(rt_decode);
pub const batch = .{ .rt = number(rt_batch), .gu = number(gu_batch), .nt = number(nt_batch) };

fn number(comptime s: []const u8) u32 {
    return std.fmt.parseInt(u32, std.mem.trimEnd(u8, s, "u"), 10) catch unreachable;
}

pub fn index(comptime name: []const u8) usize {
    @setEvalBranchQuota(10000);
    for (list, 0..) |k, i| if (comptime eql(k.name, name)) return i;
    @compileError("no kernel " ++ name);
}

fn eql(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| if (x != y) return false;
    return true;
}
