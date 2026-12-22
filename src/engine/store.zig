//! The prefix store: what the model has read, in pages of 256 tokens shared by the conversations that begin alike. A
//! complete page is copied to host memory at once, so giving up its VRAM costs nothing. Only the GPU thread uses this.
const std = @import("std");
const vk = @import("vk.zig");
const stats = @import("stats.zig");
const engine = @import("engine.zig");
const Engine = engine.Engine;

const page = engine.page;
const window_pages = engine.window / page + 1;
/// Sequences that can be in progress at once (sched.zig): their windows always have room.
pub const max_waiting = 32;

pub const Node = struct {
    parent: ?*Node,
    kids: std.ArrayList(*Node) = .empty,
    toks: [page]u32 = undefined,
    len: u32 = 0, // positions computed
    saved: u32 = 0, // of them, in host memory
    vram: ?u32 = null,
    global: ?u32 = null, // slot in the pool of global pages
    ring: ?u32 = null, // slot in the pool of ring pages
    pins: u32 = 0, // sequences that go through it
    used: u64 = 0,
    seated: u32 = 0, // of them, the ones that have a seat
    ring_used: u64 = 0,
    prompt_end: bool = false, // a prompt ended in it
    system_end: bool = false, // the system block ends in it: a compacted conversation goes on from there
    guards: u32 = 0, // sequences waiting for their turn whose window includes it
};

/// Equal slots in host memory, taken in chunks as they are needed.
const Pool = struct {
    size: u64,
    per_chunk: u32,
    max: u32,
    chunks: std.ArrayList(vk.Buf) = .empty,
    free: std.ArrayList(u32) = .empty,

    fn init(size: u64, budget: u64, floor: u64) Pool {
        const per: u32 = @intCast(@max(1, 256 * vk.MiB / size));
        return .{ .size = size, .per_chunk = per, .max = (std.math.divCeil(u32, @intCast(@max(floor, budget / size)), per) catch unreachable) * per };
    }

    fn take(p: *Pool, gpa: std.mem.Allocator) !?u32 {
        if (p.free.items.len == 0) {
            const n: u32 = @intCast(p.chunks.items.len);
            if ((n + 1) * p.per_chunk > p.max) return null;
            const b = vk.alloc(p.per_chunk * p.size, .host_cached) catch |err| {
                if (n == 0) return err;
                p.max = n * p.per_chunk; // no more memory: live with what there is
                std.debug.print("no more host memory for the cache: {d} MiB of these pages\n", .{p.max * p.size / vk.MiB});
                return null;
            };
            try p.chunks.append(gpa, b);
            for (0..p.per_chunk) |i| try p.free.append(gpa, n * p.per_chunk + p.per_chunk - 1 - @as(u32, @intCast(i)));
        }
        return p.free.pop();
    }

    fn slice(p: *const Pool, i: u32) vk.Slice {
        return vk.whole(p.chunks.items[i / p.per_chunk]).sub(i % p.per_chunk * p.size, p.size);
    }
};

/// A conversation: its tokens, and the pages of those already computed. The last page can be half full.
pub const Seq = struct {
    toks: std.ArrayList(u32) = .empty,
    pos: u32 = 0, // tokens computed
    system: u32 = 0, // tokens of the system block
    seat: ?u32 = null,
    path: std.ArrayList(*Node) = .empty,
    table: std.ArrayList(u32) = .empty, // VRAM page of each node of the path
    reused: ?u32 = null, // tokens found the first time it was placed
    guarded: []const *Node = &.{}, // its window while it waits, a part of `path`

    pub fn deinit(q: *Seq, gpa: std.mem.Allocator) void {
        std.debug.assert(q.path.items.len == 0);
        q.toks.deinit(gpa);
        q.path.deinit(gpa);
        q.table.deinit(gpa);
    }
};

pub const Store = struct {
    gpa: std.mem.Allocator,
    e: *Engine,
    root: Node = .{ .parent = null },
    vram_free: std.ArrayList(u32) = .empty,
    vram_of: []?*Node,
    globals: Pool,
    rings: Pool,
    clock: u64 = 1,
    ring_clock: u64 = 1, // ring pages saved so far
    seats: [engine.seats]?*Seq = @splat(null),
    seat_used: [engine.seats]u64 = @splat(0),
    loads: std.ArrayList(struct { node: *Node, from: u32 }) = .empty, // of `place`

    pub fn init(gpa: std.mem.Allocator, e: *Engine, host_bytes: u64) !Store {
        var s = Store{ .gpa = gpa, .e = e, .vram_of = try gpa.alloc(?*Node, e.n_pages), .globals = .init(e.opt.kv.pageBytes(), host_bytes / 2, 2 * e.n_pages), .rings = .init(e.ringPageBytes(), host_bytes / 2, window_pages * (max_waiting + 1)) };
        @memset(s.vram_of, null);
        for (0..e.n_pages) |i| try s.vram_free.append(gpa, @intCast(i));
        return s;
    }

    const Match = struct { path: std.ArrayList(*Node) = .empty, len: u32 = 0 };

    /// The longest start of `toks` whose window is kept, without the last token, which has to be computed. The same text
    /// can be there twice, the older one without its window: every way down that matches counts.
    fn match(s: *Store, toks: []const u32) !Match {
        var m = Match{};
        errdefer m.path.deinit(s.gpa);
        var way: Match = .{};
        defer way.path.deinit(s.gpa);
        try s.descend(&s.root, toks[0 .. toks.len - 1], &way, &m);
        return m;
    }

    fn descend(s: *Store, at: *Node, toks: []const u32, way: *Match, best: *Match) !void {
        const from = way.len;
        var i = at.kids.items.len;
        while (i > 0) { // the newest first: a sequence that comes back finds its own pages, not an older copy
            i -= 1;
            const k = at.kids.items[i];
            const same: u32 = @intCast(std.mem.findDiff(u32, k.toks[0..k.saved], toks[from..]) orelse k.saved);
            if (same == 0) continue;
            try way.path.append(s.gpa, k);
            way.len = from + same;
            if (way.len > best.len and windowKept(way.*)) {
                best.path.clearRetainingCapacity();
                try best.path.appendSlice(s.gpa, way.path.items);
                best.len = way.len;
            }
            if (same == page) try s.descend(k, toks, way, best);
            _ = way.path.pop();
        }
        way.len = from;
    }

    fn windowPages(len: u32) struct { u32, u32 } {
        return .{ (len -| engine.window) / page, (len + page - 1) / page };
    }

    fn windowKept(m: Match) bool {
        const a, const b = windowPages(m.len);
        for (m.path.items[a..b]) |x| if (x.ring == null) return false;
        return true;
    }

    /// Whether both can have a seat and go on writing for a while.
    pub fn fit(s: *const Store, a: *const Seq, b: *const Seq) bool {
        return a.toks.items.len / page + b.toks.items.len / page + s.e.seatPages() + 6 <= s.e.n_pages;
    }

    /// Frees the pages where the rings of the second seat go: the pages of a sequence with a seat move to others.
    fn openSeat(s: *Store) !void {
        const first = s.e.n_pages - s.e.seatPages();
        var n: usize = 0;
        for (s.vram_free.items) |v| if (v < first) {
            s.vram_free.items[n] = v;
            n += 1;
        };
        s.vram_free.shrinkRetainingCapacity(n);
        try s.e.beginCopies();
        for (first..s.e.n_pages) |v| {
            const x = s.vram_of[v] orelse continue;
            s.vram_of[v] = null;
            x.vram = null;
            if (x.seated == 0) continue;
            const to = try s.freeVram(first);
            s.vram_of[to] = x;
            x.vram = to;
            s.e.copyPage(@intCast(v), to);
            for (s.seats) |o| if (o) |q| for (q.path.items, 0..) |y, i| if (y == x) {
                q.table.items[i] = to;
            };
        }
        s.e.clearSeat();
        try s.e.submitCopies();
    }

    fn closeSeat(s: *Store) !void {
        try s.e.beginCopies();
        s.e.clearSeat();
        try s.e.submitCopies();
        for (s.e.n_pages - s.e.seatPages()..s.e.n_pages) |v| s.vram_free.appendAssumeCapacity(@intCast(v)); // it had them all at first
    }

    /// Gives `q` a seat, that of `keep` apart: its pages in VRAM and its window in the rings. `q.pos` may go back if
    /// something it needs was given up meanwhile.
    pub fn place(s: *Store, q: *Seq, keep: ?*const Seq) !void {
        s.clock += 1;
        if (q.seat) |i| {
            s.seat_used[i] = s.clock;
            // it moves if it needs the pages under its own rings, or if another has read further into the text they share
            if ((i == 0 or q.toks.items.len / page + s.e.seatPages() + 6 <= s.e.n_pages) and !s.overtaken(q)) return;
            try s.unseat(q);
        }
        var seat: u32 = 0;
        if (s.seats[0] != null and (s.seats[0] == keep or s.seats[1] == null or (s.seats[1] != keep and s.seat_used[1] < s.seat_used[0]))) seat = 1;
        if (s.seats[seat]) |o| try s.unseat(o);
        for (s.seats) |o| if (o) |x| if (!s.fit(q, x)) try s.unseat(x); // now, and not while the copies are being recorded
        if (s.seats[0] == null) seat = 0;
        if (seat == 1) try s.openSeat();
        errdefer if (seat == 1) s.closeSeat() catch {};
        var m = try s.match(q.toks.items);
        defer m.path.deinit(s.gpa);
        for (m.path.items) |x| x.pins += 1;
        unguard(q);
        s.unpin(q);
        try q.path.appendSlice(s.gpa, m.path.items);
        q.pos = m.len;
        if (q.reused == null) q.reused = m.len;
        for (q.path.items) |x| {
            x.used = s.clock;
            x.seated += 1;
        }
        errdefer for (q.path.items) |x| {
            x.seated -= 1;
        };

        // pages before copies: to find one, another sequence may have to leave its seat, and that records its own
        s.loads.clearRetainingCapacity();
        errdefer for (s.loads.items) |l| {
            s.vram_of[l.node.vram.?] = null;
            s.vram_free.appendAssumeCapacity(l.node.vram.?);
            l.node.vram = null;
        };
        // a half page is written on: it needs a page of its own, unless nobody else uses that one
        if (m.len % page != 0) {
            const x = q.path.items[q.path.items.len - 1];
            const n = m.len % page;
            if (x.kids.items.len > 0 or x.pins > 1 or n != x.len) {
                const y = try s.newNode(x.parent.?);
                y.len = n;
                @memcpy(y.toks[0..n], x.toks[0..n]);
                y.pins = 1;
                y.used = s.clock;
                y.seated = 1;
                q.path.items[q.path.items.len - 1] = y;
                x.pins -= 1;
                x.seated -= 1;
                try s.load(y, x.global.?, q);
            }
        }
        for (q.path.items) |x| if (x.vram == null) try s.load(x, x.global.?, q);
        try s.e.beginCopies();
        const a, const b = windowPages(m.len);
        for (m.path.items[a..b], a..) |x, i| {
            s.e.copyRing(seat, @intCast(i), s.rings.slice(x.ring.?), .load);
            s.touch(x);
        }
        for (s.loads.items) |l| vk.copy(s.globals.slice(l.from), s.e.pageSlice(l.node.vram.?), s.globals.size);
        vk.barrier();
        try s.e.submitCopies();
        s.loads.clearRetainingCapacity();
        q.table.clearRetainingCapacity();
        for (q.path.items) |x| try q.table.append(s.gpa, x.vram.?);
        q.seat = seat;
        s.seats[seat] = q;
        s.seat_used[seat] = s.clock;
    }

    /// Whether the store has more of what `q` is still reading than `q` itself has read.
    fn overtaken(s: *Store, q: *const Seq) bool {
        return q.toks.items.len - q.pos > 2 * page and s.known(q) > q.pos + page;
    }

    pub fn known(s: *Store, q: *const Seq) u32 {
        var m = s.match(q.toks.items) catch return 0;
        defer m.path.deinit(s.gpa);
        return m.len;
    }

    /// A VRAM page for `x`, to be filled from slot `from` of the global pages.
    fn load(s: *Store, x: *Node, from: u32, q: *const Seq) !void {
        try s.loads.ensureUnusedCapacity(s.gpa, 1);
        x.vram = try s.takeVram(x, q);
        s.loads.appendAssumeCapacity(.{ .node = x, .from = from });
    }

    pub fn reserve(s: *Store, q: *Seq, end: u32) !void {
        std.debug.assert(q.seat != null);
        while (q.path.items.len * page < end) {
            const x = try s.newNode(if (q.path.items.len == 0) &s.root else q.path.items[q.path.items.len - 1]);
            x.pins = 1;
            x.used = s.clock;
            x.seated = 1;
            try q.path.append(s.gpa, x);
            x.vram = try s.takeVram(x, q);
            try q.table.append(s.gpa, x.vram.?);
        }
    }

    /// `n` more tokens of `q` are computed; the pages they complete are copied to host memory.
    pub fn advance(s: *Store, q: *Seq, n: u32) !void {
        const from = q.pos / page;
        var left = n;
        while (left > 0) {
            const x = q.path.items[q.pos / page];
            const at = q.pos % page;
            const k = @min(left, page - at);
            @memcpy(x.toks[at..][0..k], q.toks.items[q.pos..][0..k]);
            x.len = at + k;
            if (q.pos < q.system and q.system <= q.pos + k) x.system_end = true;
            q.pos += k;
            left -= k;
        }
        const full = q.pos / page;
        if (full > from) try s.saveNodes(q, from, full);
    }

    fn saveNodes(s: *Store, q: *Seq, a: u32, b: u32) !void {
        for (q.path.items[a..b]) |x| {
            if (x.saved != x.len or x.ring == null) break;
        } else return;
        for (q.path.items[a..b]) |x| if (x.global == null) {
            x.global = try s.takeGlobal();
        };
        try s.e.beginCopies();
        for (q.path.items[a..b], a..) |x, i| {
            if (x.saved == x.len and x.ring != null) continue;
            vk.copy(s.e.pageSlice(x.vram.?), s.globals.slice(x.global.?), s.globals.size);
            if (x.ring == null) x.ring = try s.takeRing();
            if (x.ring) |r| s.e.copyRing(q.seat.?, @intCast(i), s.rings.slice(r), .save);
            s.touch(x);
            x.saved = x.len;
        }
        vk.barrier();
        try s.e.submitCopies();
    }

    fn touch(s: *Store, x: *Node) void {
        s.ring_clock += 1;
        x.ring_used = s.ring_clock;
    }

    /// Everything `q` has computed stays in host memory.
    fn unseat(s: *Store, q: *Seq) !void {
        const kept = s.keepWindow(q); // whatever happens, the seat is free
        for (q.path.items) |x| x.seated -= 1;
        s.seats[q.seat.?] = null;
        const last = q.seat == 1;
        q.seat = null;
        const a, const b = windowPages(q.pos);
        q.guarded = q.path.items[a..b];
        for (q.guarded) |x| x.guards += 1;
        if (last) try s.closeSeat();
        return kept;
    }

    /// What the pages kept in host memory take, and what they can take.
    pub fn cache(s: *const Store) stats.Cache {
        var r = stats.Cache{};
        for ([_]*const Pool{ &s.globals, &s.rings }) |p| {
            r.used_mib += (p.chunks.items.len * p.per_chunk - p.free.items.len) * p.size / vk.MiB;
            r.limit_mib += p.max * p.size / vk.MiB;
        }
        return r;
    }

    pub fn room(s: *const Store, pages: usize) bool {
        return pages <= s.globals.max;
    }

    fn unguard(q: *Seq) void {
        for (q.guarded) |x| x.guards -= 1;
        q.guarded = &.{};
    }

    /// A likely point to come back to.
    pub fn keepWindow(s: *Store, q: *Seq) !void {
        const a, const b = windowPages(q.pos);
        try s.saveNodes(q, a, b);
        for (q.path.items[a..b]) |x| s.touch(x);
    }

    pub fn promptEnds(s: *Store, q: *Seq) !void {
        try s.keepWindow(q);
        q.path.items[q.path.items.len - 1].prompt_end = true;
    }

    /// What it computed stays in the store.
    pub fn finish(s: *Store, q: *Seq) void {
        if (q.seat != null) s.unseat(q) catch |err| std.debug.print("a finished conversation is not kept: {s}\n", .{@errorName(err)});
        unguard(q);
        s.unpin(q);
    }

    fn unpin(s: *Store, q: *Seq) void {
        var i = q.path.items.len;
        while (i > 0) {
            i -= 1;
            const x = q.path.items[i];
            x.pins -= 1;
            if (x.saved == 0 and x.pins == 0) s.dropTree(x); // reserved and never filled
        }
        q.path.clearRetainingCapacity();
        q.table.clearRetainingCapacity();
    }

    fn newNode(s: *Store, parent: *Node) !*Node {
        const x = try s.gpa.create(Node);
        errdefer s.gpa.destroy(x);
        x.* = .{ .parent = parent };
        try parent.kids.append(s.gpa, x);
        return x;
    }

    fn dropTree(s: *Store, x: *Node) void {
        while (x.kids.items.len > 0) s.dropTree(x.kids.items[0]);
        std.debug.assert(x.pins == 0);
        x.kids.deinit(s.gpa);
        if (x.vram) |v| {
            s.vram_of[v] = null;
            s.vram_free.append(s.gpa, v) catch {}; // has room: it was taken from there
        }
        if (x.global) |g| s.globals.free.append(s.gpa, g) catch {};
        if (x.ring) |r| s.rings.free.append(s.gpa, r) catch {};
        const l = &x.parent.?.kids;
        _ = l.swapRemove(std.mem.findScalar(*Node, l.items, x).?);
        s.gpa.destroy(x);
    }

    /// A VRAM page for `x`, a page of `q`. If there is none, the other sequences lose their seats.
    fn takeVram(s: *Store, x: *Node, q: *const Seq) !u32 {
        const v = s.freeVram(s.e.n_pages) catch |err| blk: {
            for (s.seats) |o| if (o != null and o != q) try s.unseat(o.?);
            break :blk s.freeVram(s.e.n_pages) catch return err;
        };
        s.vram_of[v] = x;
        return v;
    }

    /// A page below `end`: a free one, or the one unused for longest that no sequence with a seat goes through.
    fn freeVram(s: *Store, end: u32) !u32 {
        if (s.vram_free.pop()) |v| return v;
        var best: ?*Node = null;
        for (s.vram_of[0..end]) |o| if (o) |n| {
            if (n.seated == 0 and (best == null or n.used < best.?.used)) best = n;
        };
        const n = best orelse return error.NoVramPages;
        defer n.vram = null;
        return n.vram.?;
    }

    fn takeGlobal(s: *Store) !u32 {
        while (true) {
            if (try s.globals.take(s.gpa)) |i| return i;
            const x = oldest(&s.root) orelse return error.NoHostPages;
            s.dropTree(x);
        }
    }

    /// The leaf nobody uses that was used longest ago.
    fn oldest(x: *Node) ?*Node {
        var best: ?*Node = null;
        for (x.kids.items) |k| {
            const y = if (k.kids.items.len > 0) oldest(k) else if (k.pins == 0) k else null;
            if (y) |n| if (best == null or n.used < best.?.used) {
                best = n;
            };
        }
        return best;
    }

    fn takeRing(s: *Store) !?u32 {
        if (try s.rings.take(s.gpa)) |i| return i;
        var best: [2]?*Node = @splat(null);
        _ = worst(&s.root, false, &best);
        const x = best[0] orelse best[1] orelse return null;
        defer x.ring = null;
        return x.ring;
    }

    const Near = struct { pages: u32, prompt: bool };

    /// The oldest ring page to give up. `best[1]`, in the window of a place a conversation is likely to go on from, only
    /// when there is no other: by age alone, one that waits for its agents would lose it. Returns how far that place is.
    fn worst(x: *Node, stale: bool, best: *[2]?*Node) Near {
        var r = Near{ .pages = std.math.maxInt(u32), .prompt = false };
        var last: u64 = 0;
        for (x.kids.items) |k| last = @max(last, k.used);
        var ways: u32 = 0;
        for (x.kids.items) |k| {
            const ends = k.kids.items.len == 0;
            const n = worst(k, ends and k.used < last, best); // stale: the text went on, but not from here
            r.pages = @min(r.pages, n.pages +| 1);
            r.prompt = r.prompt or n.prompt;
            ways += @intFromBool(!ends);
        }
        if ((x.kids.items.len == 0 and !stale) or ways > 1 or (x.prompt_end and !r.prompt) or x.system_end) r.pages = 0;
        r.prompt = r.prompt or x.prompt_end;
        if (x.ring != null and x.guards == 0) {
            const b = &best[@intFromBool(r.pages < window_pages)];
            if (b.* == null or x.ring_used < b.*.?.ring_used) b.* = x;
        }
        return r;
    }
};

test "a conversation that waits keeps its window" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var root = Node{ .parent = null };
    var clock: u64 = 0;
    const grow = struct {
        fn f(g: std.mem.Allocator, from: *Node, n: usize, t: *u64) !*Node {
            var at = from;
            for (0..n) |_| {
                const x = try g.create(Node);
                t.* += 1;
                x.* = .{ .parent = at, .ring = @intCast(t.*), .ring_used = t.*, .used = t.* };
                try at.kids.append(g, x);
                at = x;
            }
            return at;
        }
    }.f;
    const system = try grow(a, &root, 12, &clock);
    const main_ = try grow(a, system, 30, &clock);
    _ = try grow(a, main_.parent.?, 1, &clock); // the turn as the client sent it back: main_ is stale
    const end = main_.parent.?.kids.items[1];
    const agent = try grow(a, system, 100, &clock);
    var lost: u32 = 0;
    while (true) : (lost += 1) {
        var best: [2]?*Node = @splat(null);
        _ = Store.worst(&root, false, &best);
        (best[0] orelse break).ring = null;
    }
    // what is left: the ends of both, and the system prompt they share
    try std.testing.expectEqual(143 - 3 * window_pages, lost);
    for ([_]*Node{ end, agent, system }) |x| {
        var at = x;
        for (0..window_pages) |_| {
            try std.testing.expect(at.ring != null);
            at = at.parent.?;
        }
    }
}
