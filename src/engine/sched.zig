//! The GPU thread: it owns the engine and the prefix store, and takes turns between the requests so that none waits
//! minutes behind another. Moving to another conversation costs a few milliseconds of copies.
const std = @import("std");
const vk = @import("vk.zig");
const api = @import("api.zig");
const draft = @import("draft.zig");
const engine = @import("engine.zig");
const stats = @import("stats.zig");
const store = @import("store.zig");
const tk = @import("tokenizer.zig");
const Reply = @import("reply.zig").Reply;
const Stop = @import("reply.zig").Stop;
const now = @import("cmds.zig").now;
const c = vk.c;

pub const max_jobs = store.max_waiting;
const turn = 0.25; // seconds
const short = 4 * engine.max_batch; // tokens: a request with no more to read does not wait for its turn
const spare = 16; // a request sets apart 1/16 of the context to write: few write all they may
const patience = 1000; // tokens per second, about half of what is read in one

/// A request in progress. The thread of its connection creates it and sends what `out` receives; the GPU thread does
/// the rest, except while it is `searching`.
pub const Job = struct {
    gpa: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    req: api.Request,
    seq: store.Seq = .{},
    reply: Reply = undefined,
    prng: std.Random.DefaultPrng,
    ids: std.Random.DefaultPrng = undefined,
    pending: std.ArrayList(u8) = .empty, // GPU thread
    lookup: draft.Lookup = .{},
    copying: bool = false, // everything the last pass took from the text was right
    began: bool = false, // it counts on its pages; one that runs out of them has to begin again
    greeted: bool = false, // the reply has been opened
    sampled: bool = false, // the last token of seq came out of the model (or a search left it ready to go on)
    served: f64 = -1, // seconds of the GPU, counted from the `clock` it found; below 0, not in the race yet
    t0: f64,
    t_first: f64 = 0,
    decode_s: f64 = 0,
    cycles: u32 = 0,
    query: []const u8 = "",
    line: stats.Line = .{}, // what a monitor sees of it

    io: std.Io,
    mu: std.Io.Mutex = .init, // guards the rest
    out: std.ArrayList(u8) = .empty,
    state: enum { ready, searching, done } = .ready,
    failed: ?anyerror = null,
    efd: c_int, // written when `out` or `state` change
    cancel: std.atomic.Value(bool) = .init(false),

    pub fn deinit(j: *Job) void {
        j.seq.deinit(j.gpa);
        j.pending.deinit(j.gpa);
        j.lookup.deinit(j.gpa);
        j.out.deinit(j.gpa);
        j.arena.deinit();
        _ = c.close(j.efd);
        j.gpa.destroy(j);
    }

    fn publish(j: *Job, state: ?@FieldType(Job, "state")) !void {
        j.mu.lockUncancelable(j.io);
        defer j.mu.unlock(j.io);
        try j.out.appendSlice(j.gpa, j.pending.items);
        j.pending.clearRetainingCapacity();
        if (state) |s| j.state = s;
        signal(j.efd); // before letting go: once it is done, the connection frees the job
    }
};

pub fn signal(efd: c_int) void {
    const one: u64 = 1;
    _ = c.write(efd, &one, 8);
}

pub const Sched = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    e: *engine.Engine,
    s: store.Store,
    ctx: u32,
    efd: c_int, // new work
    mu: std.Io.Mutex = .init,
    jobs: std.ArrayList(*Job) = .empty,
    last: ?*const Job = null, // of the turn before; only to compare, it may be gone
    clock: f64 = turn, // what a request in the race all along would have been served
    ticked: f64 = 0,
    racers: f64 = 0, // that shared the time since then
    readers: f64 = 1, // of them, the ones with much to read
    reader: ?*const Job = null, // the one of them that takes part, with the share of all; the same goes for it
    stats: stats.Stats = .{},

    pub fn submit(d: *Sched, j: *Job) !void {
        d.mu.lockUncancelable(d.io);
        defer d.mu.unlock(d.io);
        if (d.jobs.items.len >= max_jobs) return error.Overloaded;
        try d.jobs.append(d.gpa, j);
        d.stats.requests += 1;
        signal(d.efd);
    }

    pub fn wake(d: *Sched) void {
        signal(d.efd);
    }

    pub fn run(d: *Sched) void {
        while (true) {
            const next_one = d.next();
            d.report();
            const j = next_one orelse {
                var n: u64 = 0;
                _ = c.read(d.efd, &n, 8);
                continue;
            };
            d.serve(j) catch |err| {
                if (err == error.Vulkan or err == error.GpuTimeout) {
                    std.debug.print("the GPU failed: {s}\n", .{@errorName(err)});
                    std.process.exit(1);
                }
                d.fail(j, err);
            };
        }
    }

    fn report(d: *Sched) void {
        var lines: [max_jobs]*const stats.Line = undefined;
        var n: usize = 0;
        d.mu.lockUncancelable(d.io);
        defer d.mu.unlock(d.io);
        for (d.jobs.items) |j| {
            const ours = d.ready(j); // while it is searched for, its thread has it
            const state: stats.State = if (!ours) .searching else if (!j.began) .waiting else if (writing(j)) .writing else .reading;
            if (ours) measure(j);
            if (j.line.state != state) {
                j.line.state = state;
                j.line.since = stats.wall();
                d.stats.changed = true;
            }
            lines[n] = &j.line;
            n += 1;
        }
        const t = now();
        if (d.stats.due(t)) d.stats.save(t, lines[0..n], d.s.cache());
    }

    fn measure(j: *Job) void {
        const u = j.reply.usage;
        j.line.prompt = u.prompt;
        j.line.cached = u.cached;
        j.line.read = @min(j.seq.pos, u.prompt);
        j.line.gen = u.output;
        j.line.write_s = j.decode_s;
        j.line.cycles = j.cycles;
    }

    /// One that only lacks room goes back to the queue, with what is left of it in the store. If it is alone no room will
    /// come: its context ends there, and Claude Code compacts it.
    fn fail(d: *Sched, j: *Job, err: anyerror) void {
        if (err != error.NoHostPages or d.alone(j)) {
            if (err == error.NoHostPages and j.greeted) return d.stop(j, .window) catch |e| {
                j.failed = e;
                d.finish(j, "error");
            };
            j.failed = err;
            return d.finish(j, "error");
        }
        std.debug.print("no room for a conversation of {d} tokens: it waits\n", .{j.seq.toks.items.len});
        d.s.finish(&j.seq);
        j.began = false;
        j.served = -1;
    }

    fn alone(d: *Sched, j: *const Job) bool {
        d.mu.lockUncancelable(d.io);
        defer d.mu.unlock(d.io);
        for (d.jobs.items) |k| if (k != j and k.began) return false;
        return true;
    }

    /// The request that has had least of the GPU. Of those with much to read only one takes part, with the share of all: by
    /// turns, all would begin to write when the last one could.
    fn next(d: *Sched) ?*Job {
        var i: usize = 0;
        while (true) {
            const gone = blk: {
                d.mu.lockUncancelable(d.io);
                defer d.mu.unlock(d.io);
                while (i < d.jobs.items.len) : (i += 1) if (d.jobs.items[i].cancel.load(.monotonic) and d.ready(d.jobs.items[i])) break :blk d.jobs.items[i];
                break;
            };
            d.finish(gone, "cancelled");
        }
        d.mu.lockUncancelable(d.io);
        defer d.mu.unlock(d.io);
        var best: ?*Job = null;
        var reader: ?*Job = null;
        var turn_of: f64 = 0; // of the reader
        var pages: usize = 0; // of the ones that have begun, which cannot be given up
        var largest: usize = 0;
        for (d.jobs.items) |j| if (j.began) {
            pages += d.need(j);
            largest = @max(largest, d.need(j));
        };
        const t = now();
        if (d.racers > 0) d.clock += (t - d.ticked) / d.racers;
        d.ticked = t;
        d.racers = 0;
        d.readers = 0;
        // of the one that does not fit: others pass it only if it will still fit when the largest that has begun ends
        var first: usize = 0;
        for (d.jobs.items) |j| {
            if (!d.ready(j)) {
                j.served = -1; // searching: the time it is away is no credit either
                continue;
            }
            if (!j.began) {
                const n = d.need(j);
                if (pages > 0 and !d.s.room(pages + n + (first -| largest))) {
                    if (first == 0) first = n;
                    continue;
                }
                pages += n; // the ones that came later count on what is left
            }
            if (j.served < 0) j.served = d.clock - turn; // it goes soon, but without more credit for the time it has waited
            const left: f64 = @floatFromInt(d.toRead(j));
            if (left > short) {
                const order = left - patience * (t - j.t0);
                if (reader == null or order < turn_of) {
                    reader = j;
                    turn_of = order;
                }
                d.readers += 1;
            } else if (sooner(j, best)) best = j;
            d.racers += 1;
        }
        if (reader) |j| {
            if (j != d.reader) j.served = @max(j.served, d.clock); // no credit for this one
            d.reader = j;
            if (sooner(j, best)) best = j;
        }
        return best;
    }

    fn sooner(j: *const Job, best: ?*const Job) bool {
        const b = best orelse return true;
        return j.served < b.served or (j.served == b.served and j.t0 < b.t0);
    }

    /// Tokens it has to read before it writes.
    fn toRead(d: *Sched, j: *const Job) usize {
        return j.seq.toks.items.len - if (j.began) j.seq.pos else d.s.known(&j.seq);
    }

    /// Pages set apart for a request: its text, and what it may write in a while.
    fn need(d: *const Sched, j: *const Job) usize {
        return @min(j.seq.toks.items.len + @min(j.req.max_tokens -| j.reply.usage.output, d.ctx / spare), d.ctx) / engine.page + 2;
    }

    fn ready(_: *Sched, j: *Job) bool {
        j.mu.lockUncancelable(j.io);
        defer j.mu.unlock(j.io);
        return j.state == .ready;
    }

    /// `how`: a word of the API, "error" or "cancelled".
    fn finish(d: *Sched, j: *Job, how: []const u8) void {
        measure(j);
        if (j.failed) |e| d.stats.errors += @intFromBool(e != error.NothingAllowed); // that one is a 400
        d.stats.finished(j.line, how);
        d.s.finish(&j.seq);
        {
            d.mu.lockUncancelable(d.io);
            defer d.mu.unlock(d.io);
            _ = d.jobs.orderedRemove(std.mem.findScalar(*Job, d.jobs.items, j).?);
        }
        j.publish(.done) catch {}; // after this, the job belongs to its connection
    }

    fn stop(d: *Sched, j: *Job, why: Stop) !void {
        if (why == .search) {
            j.query = why.search;
            d.s.keepWindow(&j.seq) catch |err| if (err != error.NoHostPages) return err; // it will be read again
            return j.publish(.searching);
        }
        try j.reply.end(why);
        const u = j.reply.usage;
        const t = now();
        std.debug.print("{d} tokens ({d} cached), first in {d:.2} s; {d} written at {d:.1} tok/s, {d:.2} per cycle; {s}, {d:.1} s\n", .{
            u.prompt,                                                                      u.cached,      @max(0, j.t_first - j.t0), u.output, @as(f64, @floatFromInt(u.output -| 1)) / @max(j.decode_s, 1e-6),
            @as(f64, @floatFromInt(u.output -| 1)) / @as(f64, @floatFromInt(@max(j.cycles, 1))), @tagName(why), t - j.t0,
        });
        const v = vk.vramBudget(); // Edith takes all of its own when it starts: what is missing now went to another program
        if (v.budget - v.usage < 128 << 20) std.debug.print("WARNING: the VRAM is full: the system may move part of the model to RAM and everything will be slow; close other programs\n", .{});
        d.finish(j, why.name());
    }

    fn serve(d: *Sched, j: *Job) !void {
        if (d.last != j) { // what the one before left in the GPU is on its account
            const t = now();
            try vk.wait(vk.g.submitted);
            d.mu.lockUncancelable(d.io);
            defer d.mu.unlock(d.io);
            for (d.jobs.items) |k| if (k == d.last) {
                k.served += (now() - t) / @max(d.readers, 1);
                k.line.read_s += now() - t;
            };
            d.last = j;
        }
        const t0 = now();
        try d.s.place(&j.seq, null);
        j.began = true;
        if (!j.greeted) {
            j.greeted = true;
            j.reply.usage.cached = j.seq.reused.?;
            try j.reply.begin();
            try j.publish(null);
        }
        while (now() - t0 < turn) {
            if (j.cancel.load(.monotonic)) return;
            const t = now();
            if (!writing(j)) {
                const why = try d.read(j);
                j.served += (now() - t) / @max(d.readers, 1);
                j.line.read_s += now() - t;
                if (why) |w| return d.stop(j, w);
                try j.publish(null);
                continue;
            }
            var pair = [engine.seats]*Job{ j, undefined };
            var n: usize = 1;
            if (d.partner(j)) |k| {
                try d.s.place(&k.seq, &j.seq);
                if (writing(k)) {
                    pair[1] = k;
                    n = 2;
                    if (k.seq.seat.? < j.seq.seat.?) std.mem.swap(*Job, &pair[0], &pair[1]);
                }
            }
            var why: [engine.seats]?Stop = @splat(null);
            var errs: [engine.seats]?anyerror = @splat(null);
            if (n > 1 or !j.copying or !try d.copy(j, &why[0])) try d.cycle(pair[0..n], &why, &errs);
            const took = now() - t;
            var over = false;
            for (pair[0..n], why[0..n], errs[0..n]) |x, w, err| {
                x.decode_s += took;
                x.cycles += 1;
                x.served += took / @as(f64, @floatFromInt(n));
                over = over or (x == j and (w != null or err != null));
                if (err) |e| {
                    d.fail(x, e);
                } else if (w) |y| try d.stop(x, y) else try x.publish(null);
            }
            if (over) return;
        }
    }

    /// Whether it needs a token next, and not to read.
    fn writing(j: *const Job) bool {
        return j.sampled and j.seq.toks.items.len - j.seq.pos == 1;
    }

    /// The request to write along with `j`: of those that can, the one that has had least of the GPU.
    fn partner(d: *Sched, j: *const Job) ?*Job {
        d.mu.lockUncancelable(d.io);
        defer d.mu.unlock(d.io);
        var best: ?*Job = null;
        for (d.jobs.items) |k| {
            if (k == j or !k.began or !writing(k) or k.cancel.load(.monotonic) or !d.ready(k) or !d.s.fit(&j.seq, &k.seq)) continue;
            if (best == null or k.served < best.?.served) best = k;
        }
        return best;
    }

    fn sampling(j: *const Job) draft.Sampling {
        return .{ .temp = j.req.temperature, .top_p = j.req.top_p, .top_k = j.req.top_k };
    }

    /// One batch of the prompt; after the last one, the token that follows it.
    fn read(d: *Sched, j: *Job) !?Stop {
        const q = &j.seq;
        if (q.toks.items.len >= d.ctx) return .window; // the results of a search do not fit
        const left: u32 = @intCast(q.toks.items.len - q.pos);
        const n: u32 = @min(left, engine.max_batch);
        const last = n == left;
        try d.s.reserve(q, q.pos + n);
        const ticket = try d.e.submitBatch(q.seat.?, q.toks.items[q.pos..][0..n], q.pos, q.table.items, @intFromBool(last));
        try d.s.advance(q, n);
        if (!last) return null;
        try d.s.promptEnds(q);
        try vk.wait(ticket);
        j.sampled = true;
        const t = try d.token(j, 0);
        if (j.t_first == 0) j.t_first = now();
        return d.take(j, t);
    }

    fn take(d: *Sched, j: *Job, t: u32) !?Stop {
        try j.seq.toks.append(j.gpa, t);
        const why = try j.reply.add(t);
        if (why == null and j.seq.toks.items.len >= d.ctx) return .window;
        return why;
    }

    /// A pass over up to 31 tokens that already followed the last ones in the text, without the draft: a file written again
    /// goes twice as fast. False if there is nothing that long to copy.
    fn copy(d: *Sched, j: *Job, why: *?Stop) !bool {
        const q = &j.seq;
        const hit = try j.lookup.find(j.gpa, q.toks.items);
        const m: usize = @min(engine.seats * engine.block - 1, q.toks.items.len - hit.at, j.req.max_tokens - j.reply.usage.output);
        if (hit.len < engine.block or m < engine.block + engine.block / 2 or j.reply.certain().len > 0) return false;
        var x: [engine.seats * engine.block]u32 = undefined;
        x[0] = q.toks.items[q.pos];
        @memcpy(x[1..][0..m], q.toks.items[hit.at..][0..m]);
        try d.s.reserve(q, q.pos + @as(u32, @intCast(m)) + 1);
        const halves = [2]engine.Tree{ .chain(x[0..engine.block]), .chain(x[engine.block .. m + 1]) };
        try d.e.verify(&.{
            .{ .seat = q.seat.?, .tree = &halves[0], .pos = q.pos, .pages = q.table.items },
            .{ .seat = q.seat.?, .tree = &halves[1], .pos = q.pos + engine.block, .pages = q.table.items },
        });
        const had = j.reply.usage.output;
        var n: u32 = 0;
        j.copying = while (true) : (n += 1) {
            const t = try d.token(j, n);
            why.* = try d.take(j, t);
            if (n == m or why.* != null) break true;
            if (x[n + 1] != t) break false;
        };
        drafted(j, m, had);
        try d.wrote(q, n + 1, why.* != null); // the rows are already in their places
        return true;
    }

    /// Of `n` tokens proposed for the last pass, which began with `had` tokens written, one more was not a proposal.
    fn drafted(j: *Job, n: usize, had: u32) void {
        j.line.drafted += n;
        j.line.accepted += j.reply.usage.output -| had -| 1;
    }

    /// Counts the tokens written. If the turn is `over`, not having room to keep them does not matter.
    fn wrote(d: *Sched, q: *store.Seq, n: u32, over: bool) !void {
        d.s.advance(q, n) catch |err| if (!over or err != error.NoHostPages) return err;
    }

    /// What follows a row of the last pass.
    fn token(d: *Sched, j: *Job, row: usize) !u32 {
        const sure = j.reply.certain();
        if (sure.len > 0) return sure[0];
        const p = try draft.dist(d.e.tokenRow(row), sampling(j), Reply.Filter{ .p = &j.reply });
        return p.draw(j.prng.random());
    }

    /// Drafts, verifies and takes tokens for `js`, in the order of their seats. `errs`: what went wrong with one of them
    /// does not concern the other.
    fn cycle(d: *Sched, js: []const *Job, why: []?Stop, errs: []?anyerror) !void {
        var trees: [engine.seats]engine.Tree = undefined;
        var asks: [engine.seats]engine.Ask = undefined;
        var asked: usize = 0;
        for (js, trees[0..js.len]) |j, *tree| {
            const q = &j.seq;
            const certain = j.reply.certain();
            tree.* = .chain(q.toks.items[q.pos..]);
            if (certain.len > 0) {
                for (certain[0..@min(certain.len, engine.block - 1)], 0..) |t, i| tree.add(t, i);
            } else if (d.e.opt.draft) {
                asks[asked] = .{ .seat = q.seat.?, .tok = tree.tok[0], .pos = q.pos };
                asked += 1;
            }
        }
        if (asked > 0) try d.e.propose(asks[0..asked]);
        for (asks[0..asked], 0..) |a, k| for (js, trees[0..js.len]) |j, *tree| if (j.seq.seat == a.seat) {
            const toks = j.seq.toks.items;
            tree.* = try draft.grow(d.e, k * engine.block, toks, try j.lookup.find(j.gpa, toks), @min(engine.block - 1, j.req.max_tokens - j.reply.usage.output), j.req.temperature);
        };
        var passes: [engine.seats]engine.Pass = undefined;
        for (js, trees[0..js.len]) |j, *tree| try d.s.reserve(&j.seq, j.seq.pos + @as(u32, @intCast(tree.n)));
        for (js, trees[0..js.len], passes[0..js.len]) |j, *tree, *p| p.* = .{ .seat = j.seq.seat.?, .tree = tree, .pos = j.seq.pos, .pages = j.seq.table.items };
        try d.e.verify(passes[0..js.len]);
        for (js, trees[0..js.len], why[0..js.len], errs[0..js.len], 0..) |j, *tree, *w, *err, k| {
            const had = j.reply.usage.output;
            const guess = j.reply.certain().len == 0;
            defer if (guess) drafted(j, tree.n - 1, had);
            w.* = d.accept(j, tree, k, js.len) catch |e| blk: {
                if (e == error.Vulkan or e == error.GpuTimeout) return e;
                err.* = e;
                break :blk null;
            };
        }
    }

    /// For the k-th of the `of` conversations of the last pass.
    fn accept(d: *Sched, j: *Job, tree: *const engine.Tree, k: usize, of: usize) !?Stop {
        var path: [engine.block]u8 = @splat(0);
        var n: u32 = 1;
        const why = while (true) : (n += 1) {
            const t = try d.token(j, k * engine.block + path[n - 1]);
            if (try d.take(j, t)) |x| break x;
            const row = tree.next(path[n - 1], t) orelse break null;
            path[n] = @intCast(row);
        };
        j.copying = n == engine.block;
        try d.e.commit(k, of, path[0..n]);
        try d.wrote(&j.seq, n, why != null);
        return why;
    }
};
