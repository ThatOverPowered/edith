//! Muse and its DFlash-2 draft on the GPU. The same math as src/models/muse-glimmer.cpp and dflash2.cpp of
//! llama.cpp; the element orders are in shaders/common.glsl, weights.glsl and kv.glsl.
const std = @import("std");
const vk = @import("vk.zig");
const gguf = @import("gguf.zig");
const weights = @import("weights.zig");
const load = @import("load.zig");
const dequant = @import("dequant.zig");
const kernels = @import("kernels.zig");
const vm = @import("vmath.zig");
const c = vk.c;

pub const dim = 6656;
pub const ffn = 19968;
pub const n_vocab = 202048;
pub const n_layers = 52;
pub const window = 2048;
pub const heads = 32;
pub const global_layers = n_layers / 4;
pub const block = 16; // tokens per draft block, and slots of a matrix pass
/// Conversations that can share a pass: 32 rows cost little more than 16. The rings of the second take the last pages
/// of the global cache, and only while it is in use (store.zig).
pub const seats = 2;
pub const mask_token = 201818;
const draft_layers = 5;
const draft_kv_heads = 8;
const taps = [_]u32{ 2, 14, 26, 38, 50 }; // layers whose input feeds the draft
pub const rank = 256; // of the draft's selector

/// Tokens per prefill pass.
pub const max_batch = 512;
/// Tiles of 16 positions in the ring of a local layer: the window, a batch, and what a range of tiles rounds up.
const ring_tiles = (window + max_batch) / 16;
pub const page = 256; // positions per page of the global cache

const theta = 500000.0;
const x_bytes = dim * 2; // a token's swizzled f16 input
const feat_bytes = taps.len * x_bytes;
const rec_bytes = 528; // attn.comp
const rows_max = seats * block; // of the passes that write
const local_ring_bytes: u64 = (n_layers - global_layers) * 2 * ring_tiles * 8192;
const draft_ring_bytes: u64 = draft_layers * draft_kv_heads * ring_tiles * 8192;

pub const KvFmt = enum {
    f16,
    k6v4, // kv.glsl

    fn tileBytes(f: KvFmt) u64 {
        return switch (f) {
            .f16 => 8192,
            .k6v4 => 3072,
        };
    }

    pub fn pageBytes(f: KvFmt) u64 {
        return global_layers * 2 * 16 * f.tileBytes();
    }
};

/// Muse's output scale and soft cap, from a raw product of the head to a logit.
pub fn cap(v: f32) f32 {
    return 20.0 * std.math.tanh(v * (0.1961161 / 20.0));
}

pub fn capV(v: vm.V) vm.V {
    return @as(vm.V, @splat(20)) * vm.tanh(v * @as(vm.V, @splat(0.1961161 / 20.0)));
}

pub const Mat = struct { addr: u64, fmt: weights.Fmt, rows: u32, cols: u32 };

const Layer = struct {
    q: Mat,
    k: Mat,
    v: Mat,
    gate: Mat,
    out: Mat,
    ffn_gate: Mat,
    ffn_up: Mat,
    ffn_down: Mat,
    attn_norm: u64,
    q_norm: u64,
    k_norm: u64,
    post_attn: u64,
    ffn_norm: u64,
    post_ffn: u64,
};

const DraftLayer = struct {
    q: Mat,
    k: Mat,
    v: Mat,
    out: Mat,
    ffn_gate: Mat,
    ffn_up: Mat,
    ffn_down: Mat,
    attn_proj: Mat,
    ffn_proj: Mat,
    attn_base: u64,
    ffn_base: u64,
    attn_norm: u64,
    q_norm: u64,
    k_norm: u64,
    ffn_norm: u64,
};

const PcMm = extern struct { w: u64, w2: u64 = 0, x: u64, y: u64, grid: u64, blocks: u32, tiles: u32, x_tok: u32, y_tok: u32, tokens: u32 };
const PcResid = extern struct { o: u64, wo: u64 = 0, h: u64 = 0, wx: u64 = 0, x: u64 = 0, feat: u64 = 0, dim: u32 = dim, flags: u32 = 0, feat_tok: u32 = feat_bytes, eps: f32 = 1e-8, dyn: u64 = 0, base: u64 = 0 };
const add = 1;
const norm = 2;
const PcDconv = extern struct { x: u64, dyn: u64, base: u64, y: u64, dim: u32 = dim };
const PcQnorm = extern struct { q: u64, w: u64, par: u64, y: u64, heads: u32 = heads, rope: u32 };
const PcKvw = extern struct { k: u64, v: u64, w: u64, par: u64, base: u64, heads: u32, rope: u32, page_bytes: u32 = 0, off: u32 = 0, ring: u32 = 0, head_tiles: u32, from: u64 };
const PcAttn = extern struct { q: u64, par: u64, base: u64, y: u64, heads: u32 = heads, group: u32, window: u32, block: u32, spt: u32, nz: u32, page_bytes: u32 = 0, off: u32 = 0, ring: u32 = 0, head_tiles: u32, tokens: u32 };
const PcTopk = extern struct { v: u64, h: u64, o: u64, n: u32 = n_vocab, k: u32 = top_k };
const PcMerge = extern struct { rec: u64, gate: u64, x: u64, heads: u32 = heads, nz: u32 };

const in_place = 0xfedcba9876543210;

const par_seen = 2 * 4;
const par_pages = 128;
const par_rope = 8192;
const par_bytes = par_rope + max_batch * 64 * 8;
/// The pages of the longest context, and of a batch past its end, fill the space between the two.
pub const max_ctx = ((par_rope - par_pages) / 4 - max_batch / page) * page;

/// Up to 16 tokens to verify in one pass. Row 0 goes after everything in the cache, and each other row after its
/// parent, a row before it: several ways to go on share the pass, and none sees the others.
pub const Tree = struct {
    n: usize = 0,
    tok: [block]u32 = undefined,
    parent: [block]u8 = undefined,
    depth: [block]u8 = undefined,
    seen: [block]u16 = undefined, // the row and the ones it goes after

    pub fn add(t: *Tree, tok: u32, parent: usize) void {
        const i = t.n;
        t.tok[i] = tok;
        t.parent[i] = @intCast(parent);
        t.depth[i] = if (i == 0) 0 else t.depth[parent] + 1;
        t.seen[i] = (if (i == 0) 0 else t.seen[parent]) | @as(u16, 1) << @intCast(i);
        t.n += 1;
    }

    pub fn chain(toks: []const u32) Tree {
        var t = Tree{};
        for (toks, 0..) |x, i| t.add(x, i -| 1);
        return t;
    }

    /// The row that goes on from `row` with `tok`.
    pub fn next(t: *const Tree, row: usize, tok: u32) ?usize {
        for (row + 1..t.n) |i| if (t.parent[i] == row and t.tok[i] == tok) return i;
        return null;
    }
};

/// What the CPU writes for a pass: parameters and embedding rows, read by the GPU from host memory.
pub const Inputs = struct {
    par: vk.Buf,
    emb: vk.Buf,
    par_gpu: vk.Slice, // its copy in VRAM: the kernels read it many times

    fn allocHost(in: *Inputs, tokens: u64) !void {
        in.par = try vk.alloc(par_bytes, .host_wc);
        in.emb = try vk.alloc(tokens * dim * 4, .host_wc);
    }

    /// Start of a pass: after everything submitted before it, with its parameters in VRAM.
    fn record(in: Inputs, n: u32) void {
        vk.barrier();
        vk.copy(vk.whole(in.par), in.par_gpu, par_rope + n * 64 * 8);
        vk.barrier();
    }

    fn row(in: Inputs, i: usize) []f32 {
        return @as([*]f32, @ptrCast(@alignCast(in.emb.map.?)))[i * dim ..][0..dim];
    }
};

/// A pass recorded once and submitted many times.
const Recorded = struct { cmd: c.VkCommandBuffer = null, key: u64 = stale };
const stale = std.math.maxInt(u64);

/// What a conversation has in a pass: `n` tokens from row `at` on, with its own parameters and rings.
const Share = struct {
    in: Inputs,
    seat: u32,
    at: u32 = 0,
    n: u32,
    total: u32,
    ranges: u32 = kernels.attn_ranges, // of the global attention, at most
};

/// Tokens to verify after the `pos` in the cache of the conversation in `seat`.
pub const Pass = struct { seat: u32, tree: *const Tree, pos: u32, pages: []const u32 };
/// The last token of a conversation, not through the model yet, for the draft to go on from.
pub const Ask = struct { seat: u32, tok: u32, pos: u32 };

pub const Options = struct {
    kv: KvFmt = .k6v4,
    ctx: u32 = 262144,
    draft: bool = true,
    full: u32 = 0, // rows of whole logits that every pass leaves in host memory (for kld), instead of the largest ones
};

/// The largest logits of a token, in no order: the K largest and some more (shaders/topk.comp).
pub const Row = struct {
    e: *Engine,
    r: usize, // its row in `out`
    list: [*]const u32,
    const cap_pairs = 256;

    pub const Entry = extern struct { id: u32, v: f32 };

    /// null: there were too many; `whole` has them all.
    pub fn entries(r: Row) ?[]const Entry {
        const n = r.list[0];
        return if (n > cap_pairs) null else @as([*]const Entry, @ptrCast(r.list + 1))[0..n];
    }

    /// The whole row, brought from the GPU. It holds until the next call.
    pub fn whole(r: Row) ![]const f32 {
        const e = r.e;
        try e.beginCopies();
        vk.copy(e.out.sub(r.r * n_vocab * 4, n_vocab * 4), e.logits_host, n_vocab * 4);
        vk.toHost();
        try e.submitCopies();
        try vk.wait(vk.g.submitted);
        return e.logits(0);
    }
};
pub const top_k = 64; // what the lists are sure to hold
const list_words = 1 + 2 * Row.cap_pairs;
const hist_words = 2 + 256;

pub const Engine = struct {
    gpa: std.mem.Allocator,
    file: gguf.File,
    draft_file: ?gguf.File = null,
    embd: *const gguf.Tensor,
    opt: Options,
    arena: vk.Arena, // weights
    work: vk.Arena, // activations and caches
    host: vk.Arena,
    pipes: [kernels.list.len]c.VkPipeline = @splat(null),

    layers: [n_layers]Layer = undefined,
    out_norm: u64 = 0,
    lm_head: Mat = undefined,
    grid: u64 = 0,
    draft: [draft_layers]DraftLayer = undefined,
    fc: Mat = undefined,
    enc_norm: u64 = 0,
    draft_out_norm: u64 = 0,
    sel_hidden: Mat = undefined,
    sel_prev: []const u8 = &.{}, // bf16, rank per token
    sel_next: []const u8 = &.{},

    kv: vk.Slice = undefined, // pages of the global layers
    n_pages: u32 = 0,
    ring: vk.Slice = undefined, // the local layers' rings
    draft_ring: vk.Slice = undefined,

    h: vk.Slice = undefined,
    x: vk.Slice = undefined,
    x2: vk.Slice = undefined,
    o: vk.Slice = undefined,
    q: vk.Slice = undefined,
    gate: vk.Slice = undefined,
    kvs: vk.Slice = undefined, // K and V before the cache
    qn: vk.Slice = undefined,
    rec: vk.Slice = undefined,
    g: vk.Slice = undefined,
    feat: vk.Slice = undefined,
    dyn: vk.Slice = undefined,
    out: vk.Slice = undefined, // logits in VRAM
    hist: vk.Slice = undefined,
    lists: vk.Slice = undefined,
    logits_host: vk.Slice = undefined, // whole rows
    lists_host: vk.Slice = undefined,
    draft_host: vk.Slice = undefined, // the lists of the rows and then rows x rank of the selector

    in: [2]Inputs = undefined,
    draft_in: [seats]Inputs = undefined,
    prefill_cmd: [2]c.VkCommandBuffer = undefined,
    frame: u1 = 0,
    frame_ticket: [2]u64 = .{ 0, 0 },
    copy_cmd: [8]c.VkCommandBuffer = undefined,
    copy_ticket: [8]u64 = @splat(0),
    copy_next: usize = 0,
    verify_cmd: [seats][block]Recorded = @splat(@splat(.{})),
    draft_cmd: [seats]Recorded = @splat(.{}),
    shared_cmd: [2]Recorded = @splat(.{}), // verify and draft for all the seats
    last: [seats]Share = undefined, // of the last verify

    pub fn init(gpa: std.mem.Allocator, model: [*:0]const u8, draft_path: ?[*:0]const u8, opt: Options) !*Engine {
        const e = try gpa.create(Engine);
        errdefer gpa.destroy(e);
        const file = try gguf.File.open(gpa, model);
        e.* = .{ .gpa = gpa, .file = file, .embd = undefined, .opt = opt, .arena = .{ .where = .vram }, .work = .{ .where = .vram }, .host = .{ .where = .host_cached } };
        e.opt.draft = draft_path != null;
        e.embd = e.file.tensor("token_embd.weight") orelse return error.MissingTensor;
        if (e.embd.dims[0] != dim or e.embd.dims[1] != n_vocab) return error.AnotherModel;
        if (draft_path) |p| e.draft_file = try gguf.File.open(gpa, p);
        inline for (kernels.list, 0..) |k, i| e.pipes[i] = try vk.pipeline(@embedFile(k.name ++ ".spv"), 64);
        try e.checkLayout();
        try load.all(e);
        // the pages of what is in VRAM by now would count as memory of this process, the first one the kernel would kill
        for ([_]?gguf.File{ e.file, e.draft_file }) |f| if (f) |x| {
            _ = c.madvise(@constCast(x.map.ptr), x.map.len, c.MADV_DONTNEED);
        };
        try e.allocWork();
        return e;
    }

    pub fn deinit(e: *Engine) void {
        _ = c.vkDeviceWaitIdle(vk.g.dev);
        for (e.in) |in| {
            vk.free(in.par);
            vk.free(in.emb);
        }
        for (e.draft_in) |in| {
            vk.free(in.par);
            vk.free(in.emb);
        }
        for (e.pipes) |p| vk.destroyPipeline(p);
        e.arena.deinit();
        e.work.deinit();
        e.host.deinit();
        if (e.draft_file) |*f| f.close(e.gpa);
        e.file.close(e.gpa);
        e.gpa.destroy(e);
    }

    /// The matrix kernels write registers directly: that needs the layout common.glsl describes.
    fn checkLayout(e: *Engine) !void {
        const b = try vk.alloc(256, .host_cached);
        defer vk.free(b);
        const ok: *volatile u32 = @ptrCast(@alignCast(b.map.?));
        ok.* = 0;
        const cmd = try vk.newCmd();
        try vk.begin(cmd);
        e.run("cm_layout", extern struct { ok: u64 }{ .ok = b.addr }, 1, 1, 1);
        vk.toHost();
        try vk.end();
        try vk.wait(try vk.submit(cmd));
        if (ok.* != 1) return error.MatrixLayoutNotSupported;
    }

    fn run(e: *Engine, comptime name: []const u8, pc: anytype, x: u32, y: u32, z: u32) void {
        tag(name);
        vk.dispatch(e.pipes[comptime kernels.index(name)], pc, x, y, z);
    }

    /// Names the work up to the next barrier for the profiler; the first name stays.
    fn tag(name: []const u8) void {
        if (vk.prof_on and vk.prof_cur.len == 0) vk.prof_cur = name;
    }

    fn allocWork(e: *Engine) !void {
        const B = max_batch;
        e.n_pages = (e.opt.ctx + page - 1) / page + max_batch / page;
        if (e.opt.ctx <= 131072) e.n_pages += e.seatPages(); // there is room to spare
        const list = .{
            .{ &e.kv, e.n_pages * e.opt.kv.pageBytes() },
            .{ &e.ring, local_ring_bytes },
            .{ &e.draft_ring, if (e.opt.draft) draft_ring_bytes else 256 },
            .{ &e.h, B * dim * 4 },
            .{ &e.x, B * x_bytes },
            .{ &e.x2, B * x_bytes },
            .{ &e.o, B * dim * 4 },
            .{ &e.q, B * 4096 * 10 }, // and the next two
            .{ &e.kvs, @max(B * 2048 * 4, (n_layers + draft_layers * 4) * rows_max * 2048) },
            .{ &e.rec, @as(u64, block * heads * rec_bytes) * @max(kernels.attn_ranges, B / block * 2) },
            .{ &e.dyn, rows_max * 1664 * 4 },
            .{ &e.out, @max(@as(u64, @max(e.opt.full, rows_max)) * n_vocab * 4, B * feat_bytes) },
            .{ &e.hist, rows_max * hist_words * 4 },
            .{ &e.lists, rows_max * list_words * 4 },
            .{ &e.in[0].par_gpu, par_bytes },
            .{ &e.in[1].par_gpu, par_bytes },
            .{ &e.draft_in[0].par_gpu, par_bytes },
            .{ &e.draft_in[1].par_gpu, par_bytes },
        };
        var sizes: [list.len]u64 = undefined;
        inline for (list, 0..) |x, i| sizes[i] = x[1];
        try e.work.plan(&sizes);
        inline for (list) |x| x[0].* = try e.work.alloc(x[1]);
        e.feat = e.out.sub(0, B * feat_bytes); // the draft's cache takes it before the head writes
        e.gate = e.q.sub(B * 4096 * 4, B * 4096 * 4);
        e.qn = e.q.sub(B * 4096 * 8, B * 4096 * 2);
        e.g = e.q.sub(0, B * ffn * 2); // the attention has finished with them when the ffn starts
        const host = .{ .{ &e.logits_host, @as(u64, @max(e.opt.full, 1)) * n_vocab * 4 }, .{ &e.lists_host, rows_max * list_words * 4 }, .{ &e.draft_host, rows_max * (list_words + rank) * 4 } };
        try e.host.plan(&.{ host[0][1], host[1][1], host[2][1] });
        inline for (host) |x| x[0].* = try e.host.alloc(x[1]);
        for (&e.in) |*in| try in.allocHost(max_batch);
        for (&e.draft_in) |*in| try in.allocHost(block);
        for (&e.prefill_cmd) |*x| x.* = try vk.newCmd();
        for (&e.copy_cmd) |*x| x.* = try vk.newCmd();
        for (&e.verify_cmd) |*l| for (l) |*x| {
            x.cmd = try vk.newCmd();
        };
        for (&e.draft_cmd) |*x| x.cmd = try vk.newCmd();
        for (&e.shared_cmd) |*x| x.cmd = try vk.newCmd();
        const cmd = e.prefill_cmd[0];
        try vk.begin(cmd);
        for ([_]vk.Slice{ e.kv, e.ring, e.draft_ring }) |s| vk.fill(s, 0); // never anything infinite (clearSeat)
        vk.fill(e.x, 0);
        vk.fill(e.x2, 0);
        vk.fill(e.g, 0);
        vk.fill(e.feat, 0);
        try vk.end();
        try vk.wait(try vk.submit(cmd));
    }

    /// The shortest ranges of tiles that are not too many: each one is a chain of dependent steps, and long ones leave the
    /// GPU idle.
    fn ranges(n: u32, most: u32) struct { spt: u32, nz: u32 } {
        const tiles = (n + 15) / 16;
        var spt: u32 = 8;
        while (tiles > spt * most) spt *= 2;
        return .{ .spt = spt, .nz = (tiles + spt - 1) / spt };
    }

    /// Fills the inputs of a pass over `toks` at position `pos`, one after another unless there is a tree. `pages`: the
    /// sequence's pages of the global cache.
    pub fn setInputs(e: *Engine, in: Inputs, toks: []const u32, tree: ?*const Tree, pos: u32, pages: []const u32) !void {
        const p = in.par.map.?;
        const w: [*]u32 = @ptrCast(@alignCast(p));
        w[0] = pos;
        w[1] = @intCast(toks.len);
        for (w[par_seen / 4 ..][0..block], 0..) |*x, i| x.* = if (tree) |t| (if (i < t.n) @as(u32, t.depth[i]) << 16 | t.seen[i] else 0) else @intCast(i << 16 | ((@as(u32, 2) << @intCast(i)) - 1));
        @memcpy(w[par_pages / 4 ..][0..pages.len], pages);
        const r: [*]f32 = @ptrCast(@alignCast(p + par_rope));
        for (0..toks.len) |t| for (0..64) |i| {
            const a = @as(f64, @floatFromInt(pos + if (tree) |x| x.depth[t] else t)) * freq[i];
            r[(t * 64 + i) * 2] = @floatCast(@cos(a));
            r[(t * 64 + i) * 2 + 1] = @floatCast(@sin(a));
        };
        const rb = e.embd.type.rowBytes(dim);
        var row: [dim]f32 = undefined;
        for (toks, 0..) |id, i| {
            try dequant.row(e.embd.type, e.embd.data[id * rb ..][0..rb], &row);
            @memcpy(in.row(i), &row);
        }
    }

    const freq = blk: {
        @setEvalBranchQuota(100000);
        var f: [64]f64 = undefined;
        for (&f, 0..) |*x, i| x.* = @exp(-@log(@as(f64, theta)) * @as(f64, @floatFromInt(i)) / 64.0);
        break :blk f;
    };

    pub fn mm(e: *Engine, m: Mat, x: u64, x_tok: u32, y: u64, n: u32) void {
        const pc = PcMm{ .w = m.addr, .x = x, .y = y, .grid = e.grid, .blocks = m.cols / 256, .tiles = m.rows / 16, .x_tok = x_tok, .y_tok = m.rows * 4, .tokens = n };
        switch (m.fmt) {
            inline else => |f| if (n > rows_max)
                e.run("mmb_" ++ comptime suffix(f), pc, (pc.tiles + 8 * batch.rt - 1) / (8 * batch.rt), tokenGroups(n), 1)
            else if (n > block)
                e.run("mm2_" ++ comptime suffix(f), pc, pc.tiles / kernels.decode_rt, 1, 1)
            else
                e.run("mm_" ++ comptime suffix(f), pc, pc.tiles / kernels.decode_rt, 1, 1),
        }
    }

    pub fn mmgu(e: *Engine, gate: Mat, up: Mat, x: u64, y: u64, n: u32) void {
        const pc = PcMm{ .w = gate.addr, .w2 = up.addr, .x = x, .y = y, .grid = e.grid, .blocks = gate.cols / 256, .tiles = gate.rows / 16, .x_tok = x_bytes, .y_tok = ffn * 2, .tokens = n };
        switch (gate.fmt) {
            inline else => |f| if (n > rows_max)
                e.run("mmgub_" ++ comptime suffix(f), pc, (pc.tiles + 8 * batch.gu - 1) / (8 * batch.gu), tokenGroups(n), 1)
            else if (n > block)
                e.run("mmgu2_" ++ comptime suffix(f), pc, pc.tiles, 1, 1)
            else
                e.run("mmgu_" ++ comptime suffix(f), pc, pc.tiles, 1, 1),
        }
    }

    const batch = kernels.batch;

    fn tokenGroups(n: u32) u32 {
        return (n + 16 * batch.nt - 1) / (16 * batch.nt);
    }

    fn suffix(comptime f: weights.Fmt) []const u8 {
        return switch (f) {
            .q4_k => "Q4_K",
            .q5_k => "Q5_K",
            .iq3_s => "IQ3_S",
            .iq3_xxs => "IQ3_XXS",
            .iq2_s => "IQ2_S",
            .f16 => "F16",
        };
    }

    fn attention(e: *Engine, fmt: KvFmt, pc_: PcAttn, n: u32) void {
        var pc = pc_;
        const wide = n > block; // prefill: four tiles of queries share each K and V
        const tiles = (n * pc.group + 15) / 16;
        const kvh = heads / pc.group;
        pc.tokens = n;
        switch (fmt) {
            inline else => |f| if (wide) {
                e.run("attn_" ++ @tagName(f) ++ "_4", pc, (tiles + 3) / 4, kvh, pc.nz);
            } else {
                const tq = if (f == .f16) 1 else kernels.attn_tq;
                e.run("attn_" ++ @tagName(f) ++ "_1", pc, (tiles + tq - 1) / tq, kvh, pc.nz);
            },
        }
    }

    /// The 52 layers; leaves the normalized output in `x`. The rows between two parts compute nothing useful.
    fn recordModel(e: *Engine, parts: []const Share, n: u32, feed: bool) void {
        for (parts) |p| p.in.record(p.n);
        for (parts) |p| e.run("resid", PcResid{ .o = p.in.emb.addr, .h = e.h.addr + p.at * dim * 4, .wx = e.layers[0].attn_norm, .x = e.x.addr + p.at * x_bytes, .flags = norm, .eps = 1e-5 }, p.n, 1, 1);
        for (&e.layers, 0..) |*l, il| {
            const global = il % 4 == 3;
            const gk = e.rawKv(il, n);
            vk.barrier();
            tag(if (l.q.fmt == .q5_k) "qkvg q5" else "qkvg q4");
            e.mm(l.k, e.x.addr, x_bytes, gk, n);
            e.mm(l.v, e.x.addr, x_bytes, gk + n * 1024, n);
            e.mm(l.q, e.x.addr, x_bytes, e.q.addr, n);
            e.mm(l.gate, e.x.addr, x_bytes, e.gate.addr, n);
            vk.barrier();
            for (parts) |p| {
                e.run("qnorm", PcQnorm{ .q = e.q.addr + p.at * 4096 * 4, .w = l.q_norm, .par = p.in.par_gpu.addr, .y = e.qn.addr + p.at * 4096 * 2, .rope = if (global) 0 else 1 }, heads, p.n, 1);
                e.recordKv(p, il, n, in_place, p.n);
            }
            vk.barrier();
            tag(if (global) "attn global" else "attn local");
            for (parts) |p| e.attention(if (global) e.opt.kv else .f16, e.modelAttention(p, il), p.n);
            vk.barrier();
            for (parts) |p| e.run("attn_merge", PcMerge{ .rec = e.recOf(p), .gate = e.gate.addr + p.at * 4096 * 4, .x = e.x2.addr + p.at * 8192, .nz = e.modelAttention(p, il).nz }, heads, p.n, 1);
            vk.barrier();
            tag(switch (l.out.fmt) {
                inline else => |f| "out " ++ @tagName(f),
            });
            e.mm(l.out, e.x2.addr, 8192, e.o.addr, n);
            vk.barrier();
            e.run("resid", PcResid{ .o = e.o.addr, .wo = l.post_attn, .h = e.h.addr, .wx = l.ffn_norm, .x = e.x.addr, .flags = add | norm }, n, 1, 1);
            vk.barrier();
            e.mmgu(l.ffn_gate, l.ffn_up, e.x.addr, e.g.addr, n);
            vk.barrier();
            tag(switch (l.ffn_down.fmt) {
                inline else => |f| "down " ++ @tagName(f),
            });
            e.mm(l.ffn_down, e.g.addr, ffn * 2, e.o.addr, n);
            vk.barrier();
            var r = PcResid{ .o = e.o.addr, .wo = l.post_ffn, .h = e.h.addr, .wx = if (il + 1 < n_layers) e.layers[il + 1].attn_norm else e.out_norm, .x = e.x.addr, .flags = add | norm };
            if (feed) for (taps, 0..) |t, k| if (t == il + 1) {
                r.feat = e.feat.addr + k * x_bytes;
            };
            e.run("resid", r, n, 1, 1);
        }
        vk.barrier();
    }

    fn modelAttention(e: *const Engine, p: Share, il: usize) PcAttn {
        var at = PcAttn{ .q = e.qn.addr + p.at * 4096 * 2, .par = p.in.par_gpu.addr, .base = e.localRing(p.seat, il), .y = e.recOf(p), .group = 16, .window = window, .block = 0, .spt = 16, .nz = 10, .ring = ring_tiles, .head_tiles = ring_tiles, .tokens = p.n };
        if (il % 4 == 3) {
            const r = ranges(p.total, p.ranges);
            at.base = e.kv.addr;
            at.window = 0;
            at.spt = r.spt;
            at.nz = r.nz;
            at.ring = 0;
            at.page_bytes = @intCast(e.opt.kv.pageBytes());
            at.off = e.pageOff(il);
            at.head_tiles = 16;
        }
        if (p.n > block) { // whole context in one range: the records of a batch do not fit otherwise
            at.spt = 1 << 20;
            at.nz = 1;
        }
        return at;
    }

    fn recOf(e: *const Engine, p: Share) u64 {
        return e.rec.addr + p.at * heads * rec_bytes * p.ranges;
    }

    /// K and V of a layer before they go to the cache. After a pass that writes they are all still there, for `commit`.
    fn rawKv(e: *const Engine, il: usize, n: u32) u64 {
        return e.kvs.addr + if (n > rows_max) 0 else il * rows_max * 2048;
    }

    /// The rings of the local layers and those of the draft.
    fn rings(e: *const Engine, seat: u32) [2]vk.Slice {
        if (seat == 0) return .{ e.ring, e.draft_ring };
        const at = (e.n_pages - e.seatPages()) * e.opt.kv.pageBytes();
        return .{ e.kv.sub(at, local_ring_bytes), e.kv.sub(at + local_ring_bytes, e.draft_ring.size) };
    }

    /// Pages of the global cache that the rings of the second seat take: the last ones.
    pub fn seatPages(e: *const Engine) u32 {
        const n = e.opt.kv.pageBytes();
        return @intCast((local_ring_bytes + draft_ring_bytes + n - 1) / n);
    }

    fn localRing(e: *const Engine, seat: u32, il: usize) u64 {
        return e.rings(seat)[0].addr + (il - il / 4) * 2 * ring_tiles * 8192;
    }

    /// Where a global layer starts in a page.
    fn pageOff(e: *const Engine, il: usize) u32 {
        return @intCast(il / 4 * 32 * e.opt.kv.tileBytes());
    }

    /// K and V of a layer to `count` places of the cache, after a pass of n rows; `from`: kvw.comp.
    fn recordKv(e: *Engine, p: Share, il: usize, n: u32, from: u64, count: u32) void {
        const k = e.rawKv(il, n) + p.at * 1024;
        var pc = PcKvw{ .k = k, .v = k + n * 1024, .w = e.layers[il].k_norm, .par = p.in.par_gpu.addr, .base = e.localRing(p.seat, il), .heads = 2, .rope = 1, .ring = ring_tiles, .head_tiles = ring_tiles, .from = from };
        if (il % 4 != 3) return e.run("kvw_f16", pc, 2, count, 1);
        pc.base = e.kv.addr;
        pc.rope = 0;
        pc.ring = 0;
        pc.page_bytes = @intCast(e.opt.kv.pageBytes());
        pc.off = e.pageOff(il);
        pc.head_tiles = 16;
        if (e.opt.kv == .k6v4) e.run("kvw_k6v4", pc, 2, count, 1) else e.run("kvw_f16", pc, 2, count, 1);
    }

    /// The head over the n tokens at `x`, and what the CPU gets of their logits.
    fn recordHead(e: *Engine, x: u64, n: u32, host: vk.Slice) void {
        tag("head");
        e.mm(e.lm_head, x, x_bytes, e.out.addr, n);
        if (e.opt.full > 0) {
            vk.barrier();
            return vk.copy(e.out, e.logits_host, @as(u64, n) * n_vocab * 4);
        }
        vk.fill(e.hist, 0);
        vk.fill(e.lists, 0);
        vk.barrier();
        const pc = PcTopk{ .v = e.out.addr, .h = e.hist.addr, .o = e.lists.addr };
        const groups = (n_vocab + 4095) / 4096;
        e.run("topk_range", pc, groups, n, 1);
        vk.barrier();
        e.run("topk_hist", pc, groups, n, 1);
        vk.barrier();
        e.run("topk_pick", pc, groups, n, 1);
        vk.barrier();
        vk.copy(e.lists, host, n * list_words * 4);
    }

    /// The draft's cache for the n rows that have just gone through the model.
    fn recordFeed(e: *Engine, parts: []const Share, n: u32) void {
        e.mm(e.fc, e.feat.addr, feat_bytes, e.o.addr, n);
        vk.barrier();
        e.run("resid", PcResid{ .o = e.o.addr, .wx = e.enc_norm, .x = e.x2.addr }, n, 1, 1);
        vk.barrier();
        if (n <= rows_max) { // the five layers at once
            for (&e.draft, 0..) |*l, i| {
                const k = e.rawFed(i, n);
                e.mm(l.k, e.x2.addr, x_bytes, k, n);
                e.mm(l.v, e.x2.addr, x_bytes, k + n * draft_kv_bytes, n);
            }
            vk.barrier();
            for (parts) |p| e.recordFed(p, n, in_place, p.n);
        } else for (&e.draft, 0..) |*l, i| {
            const v = e.kvs.addr + n * draft_kv_bytes;
            e.mm(l.k, e.x2.addr, x_bytes, e.kvs.addr, n);
            e.mm(l.v, e.x2.addr, x_bytes, v, n);
            vk.barrier();
            for (parts) |p| e.recordDraftKv(p, i, e.kvs.addr, v, in_place, p.n);
            vk.barrier();
        }
    }

    const draft_kv_bytes = draft_kv_heads * 128 * 4; // of K, or of V, per token

    fn rawFed(e: *const Engine, i: usize, n: u32) u64 {
        return e.rawKv(n_layers, n) + i * n * 2 * draft_kv_bytes;
    }

    fn recordFed(e: *Engine, p: Share, n: u32, from: u64, count: u32) void {
        for (0..draft_layers) |i| e.recordDraftKv(p, i, e.rawFed(i, n), e.rawFed(i, n) + n * draft_kv_bytes, from, count);
    }

    /// `k`, `v`: those of the pass's row 0.
    fn recordDraftKv(e: *Engine, p: Share, i: usize, k: u64, v: u64, from: u64, n: u32) void {
        e.run("kvw_f16", PcKvw{ .k = k + p.at * draft_kv_bytes, .v = v + p.at * draft_kv_bytes, .w = e.draft[i].k_norm, .par = p.in.par_gpu.addr, .base = e.draftRing(p.seat, i), .heads = draft_kv_heads, .rope = 2, .ring = ring_tiles, .head_tiles = ring_tiles, .from = from }, draft_kv_heads, n, 1);
    }

    fn draftRing(e: *const Engine, seat: u32, i: usize) u64 {
        return e.rings(seat)[1].addr + i * draft_kv_heads * ring_tiles * 8192;
    }

    /// One pass of the draft over a block per part: the last token and 15 masks. Logits and selector state go to
    /// `draft_host`.
    fn recordDraft(e: *Engine, parts: []const Share) void {
        const n: u32 = @intCast(parts.len * block);
        const k = e.kvs.addr;
        const v = k + n * draft_kv_bytes;
        for (parts) |p| p.in.record(p.n);
        for (parts) |p| e.run("resid", PcResid{ .o = p.in.emb.addr, .h = e.h.addr + p.at * dim * 4, .wx = e.draft[0].attn_norm, .x = e.x.addr + p.at * x_bytes }, p.n, 1, 1);
        for (&e.draft, 0..) |*l, i| {
            vk.barrier();
            e.mm(l.attn_proj, e.x.addr, x_bytes, e.dyn.addr, n);
            vk.barrier();
            e.recordConv(parts, l.attn_base);
            vk.barrier();
            e.mm(l.k, e.x2.addr, x_bytes, k, n);
            e.mm(l.v, e.x2.addr, x_bytes, v, n);
            e.mm(l.q, e.x2.addr, x_bytes, e.q.addr, n);
            vk.barrier();
            for (parts) |p| {
                e.run("qnorm", PcQnorm{ .q = e.q.addr + p.at * 4096 * 4, .w = l.q_norm, .par = p.in.par_gpu.addr, .y = e.qn.addr + p.at * 4096 * 2, .rope = 2 }, heads, p.n, 1);
                e.recordDraftKv(p, i, k, v, in_place, p.n);
            }
            vk.barrier();
            tag("attn draft");
            for (parts) |p| e.attention(.f16, .{ .q = e.qn.addr + p.at * 4096 * 2, .par = p.in.par_gpu.addr, .base = e.draftRing(p.seat, i), .y = e.recOf(p), .group = 4, .window = window, .block = 1, .spt = 16, .nz = 10, .ring = ring_tiles, .head_tiles = ring_tiles, .tokens = p.n }, p.n);
            vk.barrier();
            for (parts) |p| e.run("attn_merge", PcMerge{ .rec = e.recOf(p), .gate = 0, .x = e.x2.addr + p.at * 8192, .nz = 10 }, heads, p.n, 1);
            vk.barrier();
            e.mm(l.out, e.x2.addr, 8192, e.o.addr, n);
            vk.barrier();
            e.recordConvResid(parts, l.attn_base, l.ffn_norm);
            vk.barrier();
            e.mm(l.ffn_proj, e.x.addr, x_bytes, e.dyn.addr, n);
            vk.barrier();
            e.recordConv(parts, l.ffn_base);
            vk.barrier();
            e.mmgu(l.ffn_gate, l.ffn_up, e.x2.addr, e.g.addr, n);
            vk.barrier();
            e.mm(l.ffn_down, e.g.addr, ffn * 2, e.o.addr, n);
            vk.barrier();
            e.recordConvResid(parts, l.ffn_base, if (i + 1 < draft_layers) e.draft[i + 1].attn_norm else e.draft_out_norm);
        }
        vk.barrier();
        e.mm(e.sel_hidden, e.x.addr, x_bytes, e.q.addr, n);
        e.recordHead(e.x.addr, n, e.draft_host);
        vk.copy(e.q, e.draft_host.sub(rows_max * list_words * 4, rows_max * rank * 4), n * rank * 4);
        vk.toHost();
    }

    fn recordConv(e: *Engine, parts: []const Share, base: u64) void {
        for (parts) |p| e.run("dconv", PcDconv{ .x = e.x.addr + p.at * x_bytes, .dyn = e.dyn.addr + p.at * dyn_bytes, .base = base, .y = e.x2.addr + p.at * x_bytes }, p.n, 1, 1);
    }

    fn recordConvResid(e: *Engine, parts: []const Share, base: u64, next_norm: u64) void {
        for (parts) |p| e.run("resid_conv", PcResid{ .o = e.o.addr + p.at * dim * 4, .h = e.h.addr + p.at * dim * 4, .wx = next_norm, .x = e.x.addr + p.at * x_bytes, .flags = add, .dyn = e.dyn.addr + p.at * dyn_bytes, .base = base }, p.n, 1, 1);
    }

    const dyn_bytes = 1664 * 4;

    /// Submits a batch of a prompt without waiting for it; its last `rows` tokens (up to 16) get logits. All enter the
    /// draft's cache too: a conversation may go on from any of them.
    pub fn submitBatch(e: *Engine, seat: u32, toks: []const u32, pos: u32, pages: []const u32, rows: u32) !u64 {
        std.debug.assert(rows <= @max(e.opt.full, rows_max)); // the room for logits: past it, the GPU hangs
        const n: u32 = @intCast(toks.len);
        const f = e.frame;
        e.frame ^= 1;
        try vk.wait(e.frame_ticket[f]);
        const in = e.in[f];
        try e.setInputs(in, toks, null, pos, pages);
        const cmd = e.prefill_cmd[f];
        try vk.begin(cmd);
        const parts = [_]Share{.{ .in = in, .seat = seat, .n = n, .total = pos + n }};
        e.recordModel(&parts, n, e.opt.draft);
        if (e.opt.draft) e.recordFeed(&parts, n);
        vk.barrier();
        if (rows > 0) e.recordHead(e.x.addr + (n - rows) * x_bytes, rows, e.lists_host);
        vk.toHost();
        try vk.end();
        e.frame_ticket[f] = try vk.submit(cmd);
        return e.frame_ticket[f];
    }

    /// Reads `toks` at `pos` in batches; the last `rows` have logits when it returns.
    pub fn prefill(e: *Engine, toks: []const u32, pos: u32, pages: []const u32, rows: u32) !void {
        var done: u32 = 0;
        var t: u64 = 0;
        while (done < toks.len) {
            const n: u32 = @intCast(@min(max_batch, toks.len - done));
            const last = done + n == toks.len;
            t = try e.submitBatch(0, toks[done..][0..n], pos + done, pages, if (last) rows else 0);
            done += n;
        }
        try vk.wait(t);
    }

    pub const ring_pages = ring_tiles / 16;
    const ring_page = 16 * 8192; // bytes of a page in the ring of one kv head

    /// What a page of the rings takes in host memory: the local layers and the draft.
    pub fn ringPageBytes(e: *const Engine) u64 {
        return ((n_layers - global_layers) * 2 + @as(u64, if (e.opt.draft) draft_layers * draft_kv_heads else 0)) * ring_page;
    }

    pub fn beginCopies(e: *Engine) !void {
        const i = e.copy_next;
        try vk.wait(e.copy_ticket[i]);
        try vk.begin(e.copy_cmd[i]);
        vk.barrier();
    }

    pub fn submitCopies(e: *Engine) !void {
        const i = e.copy_next;
        try vk.end();
        e.copy_ticket[i] = try vk.submit(e.copy_cmd[i]);
        e.copy_next = (i + 1) % e.copy_cmd.len;
    }

    /// The pages of the second seat, to zero: what one format left there can be infinite when read as the other, and the
    /// attention only multiplies it by zero.
    pub fn clearSeat(e: *const Engine) void {
        vk.barrier();
        const n = e.seatPages() * e.opt.kv.pageBytes();
        vk.fill(e.kv.sub(e.n_pages * e.opt.kv.pageBytes() - n, n), 0);
        vk.barrier();
    }

    pub fn copyPage(e: *const Engine, from: u32, to: u32) void {
        vk.copy(e.pageSlice(from), e.pageSlice(to), e.opt.kv.pageBytes());
    }

    pub fn pageSlice(e: *const Engine, p: u32) vk.Slice {
        const n = e.opt.kv.pageBytes();
        return e.kv.sub(p * n, n);
    }

    /// Page `p` (of the sequence) of the rings, to or from `host`.
    pub fn copyRing(e: *const Engine, seat: u32, p: u32, host: vk.Slice, dir: enum { save, load }) void {
        const slot: u64 = p % ring_pages;
        var at: u64 = 0;
        for (e.rings(seat), [_]u64{ (n_layers - global_layers) * 2, if (e.opt.draft) draft_layers * draft_kv_heads else 0 }) |r, heads_| {
            if (heads_ == 0) continue;
            var regions: [(n_layers - global_layers) * 2]c.VkBufferCopy = undefined;
            for (regions[0..heads_], 0..) |*g, i| {
                const in_ring = r.off + (i * ring_pages + slot) * ring_page;
                const in_host = host.off + at;
                g.* = .{ .srcOffset = if (dir == .save) in_ring else in_host, .dstOffset = if (dir == .save) in_host else in_ring, .size = ring_page };
                at += ring_page;
            }
            if (dir == .save) vk.copyRegions(r.buf, host.buf, regions[0..heads_]) else vk.copyRegions(host.buf, r.buf, regions[0..heads_]);
        }
    }

    /// Runs one tree per conversation, in the order of their seats: the rows of the k-th start at k * block. `commit` then
    /// keeps what was right. A second tree may go on from a first one that is a whole chain.
    pub fn verify(e: *Engine, passes: []const Pass) !void {
        const shared = passes.len > 1;
        var key: u64 = 0;
        for (passes, e.last[0..passes.len], 0..) |x, *p, k| {
            const n: u32 = @intCast(x.tree.n);
            p.* = .{ .in = e.in[k], .seat = x.seat, .at = @intCast(k * block), .n = n, .total = x.pos + n, .ranges = kernels.attn_ranges / @as(u32, @intCast(passes.len)) };
            try vk.wait(e.frame_ticket[k]);
            try e.setInputs(p.in, x.tree.tok[0..n], x.tree, x.pos, x.pages);
            const ra = ranges(p.total, p.ranges);
            key = key << 32 | x.seat << 30 | n << 24 | ra.spt << 8 | ra.nz - 1;
        }
        const parts = e.last[0..passes.len];
        const r = if (shared) &e.shared_cmd[0] else &e.verify_cmd[passes[0].seat][parts[0].n - 1];
        if (r.key != key) {
            const n = e.lastRows(passes.len);
            try vk.begin(r.cmd);
            e.recordModel(parts, n, e.opt.draft);
            if (e.opt.draft) e.recordFeed(parts, n);
            vk.barrier();
            e.recordHead(e.x.addr, n, e.lists_host);
            vk.toHost();
            try vk.end();
            r.key = if (vk.prof_on) stale else key;
        }
        try vk.wait(try vk.submit(r.cmd));
    }

    fn lastRows(e: *const Engine, parts: usize) u32 {
        return e.last[parts - 1].at + e.last[parts - 1].n;
    }

    /// Leaves in the cache the rows of the last `verify` that were right for its k-th conversation (of `of`), one after
    /// another. `path`: its rows, from 0.
    pub fn commit(e: *Engine, k: usize, of: usize, path: []const u8) !void {
        var from: u64 = 0;
        for (path, 0..) |r, i| from |= @as(u64, r) << @intCast(4 * i);
        const mask = @as(u64, std.math.maxInt(u64)) >> @intCast(64 - 4 * path.len);
        if (from == in_place & mask) return;
        const n = e.lastRows(of);
        const count: u32 = @intCast(path.len);
        try e.beginCopies();
        for (0..n_layers) |il| e.recordKv(e.last[k], il, n, from, count);
        if (e.opt.draft) e.recordFed(e.last[k], n, from, count);
        try e.submitCopies();
    }

    /// The draft's view of the 15 tokens after each one: those of the k-th are in the rows from k * block on.
    pub fn propose(e: *Engine, asks: []const Ask) !void {
        var parts: [seats]Share = undefined;
        for (asks, parts[0..asks.len], 0..) |a, *p, k| {
            p.* = .{ .in = e.draft_in[a.seat], .seat = a.seat, .at = @intCast(k * block), .n = block, .total = 0, .ranges = kernels.attn_ranges / seats };
            var toks: [block]u32 = @splat(mask_token);
            toks[0] = a.tok;
            try e.setInputs(p.in, &toks, null, a.pos, &.{});
        }
        const r = if (asks.len > 1) &e.shared_cmd[1] else &e.draft_cmd[asks[0].seat];
        if (r.key != 0) {
            try vk.begin(r.cmd);
            e.recordDraft(parts[0..asks.len]);
            try vk.end();
            if (!vk.prof_on) r.key = 0;
        }
        try vk.wait(try vk.submit(r.cmd));
    }

    /// The recorded passes are recorded again (with their timestamps, to profile them).
    pub fn forget(e: *Engine) void {
        for (&e.verify_cmd) |*l| for (l) |*r| {
            r.key = stale;
        };
        for (&e.draft_cmd) |*r| r.key = stale;
        for (&e.shared_cmd) |*r| r.key = stale;
    }

    /// Whole logits of token r of the last pass, with `opt.full`.
    pub fn logits(e: *const Engine, r: usize) []const f32 {
        return @as([*]const f32, @ptrCast(@alignCast(e.logits_host.map.?)))[r * n_vocab ..][0..n_vocab];
    }

    /// Token r of the last pass of the model.
    pub fn tokenRow(e: *Engine, r: usize) Row {
        return .{ .e = e, .r = r, .list = @as([*]const u32, @ptrCast(@alignCast(e.lists_host.map.?))) + r * list_words };
    }

    /// Row i of the last pass of the draft: hole i % block of a block.
    pub fn draftRow(e: *Engine, i: usize) Row {
        return .{ .e = e, .r = i, .list = @as([*]const u32, @ptrCast(@alignCast(e.draft_host.map.?))) + i * list_words };
    }

    pub fn draftState(e: *const Engine, i: usize) *const [rank]f32 {
        return @as([*]const f32, @ptrCast(@alignCast(e.draft_host.map.?)))[rows_max * list_words + i * rank ..][0..rank];
    }
};
