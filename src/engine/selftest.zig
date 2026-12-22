//! `edith mmtest`: the matrix kernels against the CPU.
const std = @import("std");
const vk = @import("vk.zig");
const dequant = @import("dequant.zig");
const engine = @import("engine.zig");
const Engine = engine.Engine;
const Mat = engine.Mat;
const ffn = engine.ffn;

/// One matrix of each format through its kernels against the CPU reference: 16 random tokens.
pub fn run(e: *Engine, out: *std.Io.Writer) !bool {
    const cases = [_]struct { u32, []const u8, []const u8 }{
        .{ 0, "blk.0.attn_q.weight", "" },
        .{ 0, "blk.32.attn_q.weight", "" },
        .{ 0, "blk.0.attn_output.weight", "" },
        .{ 0, "blk.0.attn_gate.weight", "" },
        .{ 0, "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight" },
        .{ 0, "blk.4.ffn_gate.weight", "blk.4.ffn_up.weight" },
        .{ 0, "blk.16.ffn_gate.weight", "blk.16.ffn_up.weight" },
        .{ 0, "blk.40.ffn_gate.weight", "blk.40.ffn_up.weight" },
        .{ 1, "blk.0.attn_conv_proj.weight", "" },
        .{ 1, "selector_hidden.weight", "" },
    };
    var rng: std.Random.DefaultPrng = .init(1);
    const host = vk.whole(e.in[0].emb);
    var ok = true;
    const x = try e.gpa.alloc(f32, 16 * ffn);
    defer e.gpa.free(x);
    const row = try e.gpa.alloc(f32, ffn);
    defer e.gpa.free(row);
    const back = try vk.alloc(16 * ffn * 4, .host_cached);
    defer vk.free(back);
    for (cases) |cs| {
        const f = if (cs[0] == 0) &e.file else if (e.draft_file) |*d| d else continue;
        const t = f.tensor(cs[1]) orelse return error.MissingTensor;
        const cols: usize = @intCast(t.dims[0]);
        const rows: usize = @intCast(t.dims[1]);
        const gu = cs[2].len > 0;
        const xw: [*]u16 = @ptrCast(@alignCast(host.map.?));
        for (0..16) |tok| for (0..cols) |k| {
            const v: f16 = @floatCast(rng.random().floatNorm(f32));
            x[tok * cols + k] = v;
            const q = ((k >> 3) & 1) + 2 * ((k >> 2) & 1);
            xw[tok * cols + (k & ~@as(usize, 255)) + 64 * q + 4 * ((k >> 4) & 15) + (k & 3)] = @bitCast(v);
        };
        const cmd = e.prefill_cmd[0];
        try vk.begin(cmd);
        vk.copy(host, e.x, 16 * cols * 2);
        vk.barrier();
        const y = if (gu) e.g else e.out;
        if (gu) e.mmgu(mat(e, cs[1]), mat(e, cs[2]), e.x.addr, y.addr, 16) else e.mm(mat(e, cs[1]), e.x.addr, @intCast(cols * 2), y.addr, 16);
        vk.barrier();
        vk.copy(y, vk.whole(back), 16 * rows * @as(u64, if (gu) 2 else 4));
        vk.toHost();
        try vk.end();
        try vk.wait(try vk.submit(cmd));
        var err: f64 = 0;
        var ref: f64 = 0;
        var r: usize = 0;
        while (r < rows) : (r += 97) for (0..16) |tok| {
            var p: [2]f32 = .{ 0, 1 };
            for ([_][]const u8{ cs[1], cs[2] }, 0..) |nm, k| if (nm.len > 0) {
                const w = f.tensor(nm).?;
                const rb = w.type.rowBytes(cols);
                try dequant.row(w.type, w.data[r * rb ..][0..rb], row[0..cols]);
                var s: f64 = 0;
                for (row[0..cols], x[tok * cols ..][0..cols]) |a, b| s += @as(f64, a) * b;
                p[k] = @floatCast(s);
            };
            const want = if (gu) p[0] / (1 + @exp(-p[0])) * p[1] else p[0];
            const got: f32 = if (gu) blk: {
                const g: [*]const f16 = @ptrCast(@alignCast(back.map.?));
                const q = ((r >> 3) & 1) + 2 * ((r >> 2) & 1);
                break :blk g[tok * rows + (r & ~@as(usize, 255)) + 64 * q + 4 * ((r >> 4) & 15) + (r & 3)];
            } else @as([*]const f32, @ptrCast(@alignCast(back.map.?)))[tok * rows + r];
            err += (got - want) * (got - want);
            ref += want * want;
        };
        const rel = @sqrt(err / ref);
        ok = ok and rel < 2e-3;
        try out.print("{s:<28} {s:<8} relative error {e:.2}{s}\n", .{ cs[1], @tagName(t.type), rel, if (rel < 2e-3) "" else "  WRONG" });
    }
    return ok;
}

fn mat(e: *const Engine, nm: []const u8) Mat {
    if (std.mem.eql(u8, nm, "selector_hidden.weight")) return e.sel_hidden;
    const dot = std.mem.indexOfScalarPos(u8, nm, 4, '.').?;
    const i = std.fmt.parseInt(usize, nm[4..dot], 10) catch unreachable;
    const l = &e.layers[i];
    const s = nm[dot + 1 ..];
    if (std.mem.startsWith(u8, s, "attn_conv_proj")) return e.draft[i].attn_proj;
    if (std.mem.startsWith(u8, s, "attn_q")) return l.q;
    if (std.mem.startsWith(u8, s, "attn_output")) return l.out;
    if (std.mem.startsWith(u8, s, "attn_gate")) return l.gate;
    return if (std.mem.startsWith(u8, s, "ffn_gate")) l.ffn_gate else l.ffn_up;
}
