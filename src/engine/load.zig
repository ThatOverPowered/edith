//! Loads the weights: reordered in tiles (weights.zig) by all the threads, through two staging buffers.
const std = @import("std");
const vk = @import("vk.zig");
const gguf = @import("gguf.zig");
const weights = @import("weights.zig");
const engine = @import("engine.zig");
const c = vk.c;
const Engine = engine.Engine;
const Mat = engine.Mat;

const Job = struct { src: *const gguf.Tensor, fmt: ?weights.Fmt, dst: vk.Slice }; // fmt null: copied as it is

pub fn all(e: *Engine) !void {
    const gpa = e.gpa;
    var sizes: std.ArrayList(u64) = .empty;
    defer sizes.deinit(gpa);
    var jobs: std.ArrayList(Job) = .empty;
    defer jobs.deinit(gpa);
    try sizes.append(gpa, weights.grid_entries * 8);
    for ([_]?*const gguf.File{ &e.file, if (e.draft_file) |*f| f else null }) |mf| if (mf) |f| for (f.tensors) |*t| {
        if (onHost(t.name)) continue;
        const fmt: ?weights.Fmt = if (t.type == .f32) null else try .of(t.type);
        try jobs.append(gpa, .{ .src = t, .fmt = fmt, .dst = undefined });
        try sizes.append(gpa, packedBytes(t, fmt));
    };
    try e.arena.plan(sizes.items);
    var staging: [2]vk.Buf = undefined;
    for (&staging) |*s| s.* = try vk.alloc(128 * vk.MiB, .host_wc);
    defer for (staging) |s| vk.free(s);
    var cmds: [2]c.VkCommandBuffer = undefined;
    for (&cmds) |*x| x.* = try vk.newCmd();

    const table = try e.arena.alloc(weights.grid_entries * 8);
    e.grid = table.addr;
    weights.gridTable(staging[0].map.?[0..weights.grid_entries * 8]);
    try vk.begin(cmds[0]);
    vk.copy(vk.whole(staging[0]), table, weights.grid_entries * 8);
    try vk.end();
    try vk.wait(try vk.submit(cmds[0]));
    for (jobs.items) |*j| j.dst = try e.arena.alloc(packedBytes(j.src, j.fmt));

    // the threads fill one staging buffer while the GPU copies the other
    var tickets: [2]u64 = .{ 0, 0 };
    var cur: u1 = 0;
    var next: Cursor = .{ .jobs = jobs.items };
    while (true) {
        try vk.wait(tickets[cur]);
        const parts = try next.fill(gpa, staging[cur]);
        defer gpa.free(parts);
        if (parts.len == 0) break;
        var at: std.atomic.Value(usize) = .init(0);
        var th: [8]std.Thread = undefined;
        for (&th) |*t| t.* = try std.Thread.spawn(.{}, packParts, .{ parts, &at });
        for (th) |t| t.join();
        try vk.begin(cmds[cur]);
        for (parts) |p| vk.copy(p.staging, p.dst, p.dst.size);
        try vk.end();
        tickets[cur] = try vk.submit(cmds[cur]);
        cur ^= 1;
    }
    for (tickets) |t| try vk.wait(t);

    for (&e.layers, 0..) |*l, i| {
        var b: [64]u8 = undefined;
        const L = struct { jobs: []const Job, i: usize, b: []u8 };
        const x = L{ .jobs = jobs.items, .i = i, .b = &b };
        const m = struct {
            fn f(a: L, comptime name: []const u8) !Mat {
                return find(a.jobs, 0, try std.fmt.bufPrint(a.b, "blk.{d}." ++ name ++ ".weight", .{a.i}));
            }
        }.f;
        l.* = .{
            .q = try m(x, "attn_q"),
            .k = try m(x, "attn_k"),
            .v = try m(x, "attn_v"),
            .gate = try m(x, "attn_gate"),
            .out = try m(x, "attn_output"),
            .ffn_gate = try m(x, "ffn_gate"),
            .ffn_up = try m(x, "ffn_up"),
            .ffn_down = try m(x, "ffn_down"),
            .attn_norm = (try m(x, "attn_norm")).addr,
            .q_norm = (try m(x, "attn_q_norm")).addr,
            .k_norm = (try m(x, "attn_k_norm")).addr,
            .post_attn = (try m(x, "post_attention_norm")).addr,
            .ffn_norm = (try m(x, "ffn_norm")).addr,
            .post_ffn = (try m(x, "post_ffw_norm")).addr,
        };
        if (l.ffn_gate.fmt != l.ffn_up.fmt) return error.UnsupportedFormat;
    }
    e.out_norm = (try find(jobs.items, 0, "output_norm.weight")).addr;
    e.lm_head = try find(jobs.items, 0, "output.weight");
    if (e.draft_file) |*df| {
        const first = e.file.tensors.len - 1; // the draft's jobs come after the model's
        for (&e.draft, 0..) |*l, i| {
            var b: [64]u8 = undefined;
            const L = struct { jobs: []const Job, first: usize, i: usize, b: []u8 };
            const x = L{ .jobs = jobs.items, .first = first, .i = i, .b = &b };
            const m = struct {
                fn f(a: L, comptime name: []const u8) !Mat {
                    return find(a.jobs, a.first, try std.fmt.bufPrint(a.b, "blk.{d}." ++ name, .{a.i}));
                }
            }.f;
            l.* = .{
                .q = try m(x, "attn_q.weight"),
                .k = try m(x, "attn_k.weight"),
                .v = try m(x, "attn_v.weight"),
                .out = try m(x, "attn_output.weight"),
                .ffn_gate = try m(x, "ffn_gate.weight"),
                .ffn_up = try m(x, "ffn_up.weight"),
                .ffn_down = try m(x, "ffn_down.weight"),
                .attn_proj = try m(x, "attn_conv_proj.weight"),
                .ffn_proj = try m(x, "ffn_conv_proj.weight"),
                .attn_base = (try m(x, "attn_conv_base")).addr,
                .ffn_base = (try m(x, "ffn_conv_base")).addr,
                .attn_norm = (try m(x, "attn_norm.weight")).addr,
                .q_norm = (try m(x, "attn_q_norm.weight")).addr,
                .k_norm = (try m(x, "attn_k_norm.weight")).addr,
                .ffn_norm = (try m(x, "ffn_norm.weight")).addr,
            };
        }
        e.fc = try find(jobs.items, first, "fc.weight");
        e.enc_norm = (try find(jobs.items, first, "enc.output_norm.weight")).addr;
        e.draft_out_norm = (try find(jobs.items, first, "output_norm.weight")).addr;
        e.sel_hidden = try find(jobs.items, first, "selector_hidden.weight");
        e.sel_prev = (df.tensor("selector_predecessor.weight") orelse return error.MissingTensor).data;
        e.sel_next = (df.tensor("selector_successor.weight") orelse return error.MissingTensor).data;
    }
}

fn onHost(name: []const u8) bool {
    return std.mem.eql(u8, name, "token_embd.weight") or std.mem.eql(u8, name, "selector_predecessor.weight") or std.mem.eql(u8, name, "selector_successor.weight");
}

fn packedBytes(t: *const gguf.Tensor, fmt: ?weights.Fmt) u64 {
    return if (fmt) |f| t.elems() / 4096 * f.tileBytes() else t.data.len;
}

fn find(jobs: []const Job, first: usize, name: []const u8) !Mat {
    for (jobs[first..]) |j| if (std.mem.eql(u8, j.src.name, name)) {
        return .{ .addr = j.dst.addr, .fmt = j.fmt orelse .f16, .rows = @intCast(j.src.dims[1]), .cols = @intCast(j.src.dims[0]) };
    };
    std.debug.print("missing tensor {s}\n", .{name});
    return error.MissingTensor;
}

const Part = struct { job: *const Job, row0: usize, rows: usize, staging: vk.Slice, dst: vk.Slice };

/// Cuts the jobs into parts of a few rows of tiles that fit a staging buffer.
const Cursor = struct {
    jobs: []const Job,
    i: usize = 0,
    row: usize = 0,

    fn fill(k: *Cursor, gpa: std.mem.Allocator, staging: vk.Buf) ![]Part {
        var l: std.ArrayList(Part) = .empty;
        errdefer l.deinit(gpa);
        var used: u64 = 0;
        while (k.i < k.jobs.len) {
            const j = &k.jobs[k.i];
            const rows: usize = @intCast(j.src.dims[1]);
            const unit: usize = if (j.fmt == null) rows else 16; // a part is some units of rows
            const unit_bytes = j.dst.size / (rows / unit);
            const n = @min((rows - k.row) / unit, @max(1, vk.MiB / unit_bytes), (staging.size - used) / unit_bytes);
            if (n == 0) break;
            try l.append(gpa, .{ .job = j, .row0 = k.row, .rows = n * unit, .staging = vk.whole(staging).sub(used, n * unit_bytes), .dst = j.dst.sub(k.row / unit * unit_bytes, n * unit_bytes) });
            used += std.mem.alignForward(u64, n * unit_bytes, 256);
            if (used > staging.size) used = staging.size;
            k.row += n * unit;
            if (k.row == rows) {
                k.i += 1;
                k.row = 0;
            }
        }
        return l.toOwnedSlice(gpa);
    }
};

fn packParts(parts: []const Part, at: *std.atomic.Value(usize)) void {
    while (true) {
        const i = at.fetchAdd(1, .monotonic);
        if (i >= parts.len) return;
        const p = parts[i];
        const out = p.staging.map.?[0..p.dst.size];
        const fmt = p.job.fmt orelse {
            @memcpy(out, p.job.src.data[0..p.dst.size]);
            continue;
        };
        const row_bytes = p.job.src.type.rowBytes(p.job.src.dims[0]);
        const blocks: usize = @intCast(p.job.src.dims[0] / 256);
        const tb = fmt.tileBytes();
        var tile: [weights.max_tile]u8 = undefined;
        var o: usize = 0;
        var r = p.row0;
        while (r < p.row0 + p.rows) : (r += 16) for (0..blocks) |b| {
            weights.packTile(fmt, p.job.src.data[r * row_bytes + b * (row_bytes / blocks) ..], row_bytes, tile[0..tb]);
            @memcpy(out[o..][0..tb], tile[0..tb]); // staging is write-combined: whole tiles, in order
            o += tb;
        };
    }
}
