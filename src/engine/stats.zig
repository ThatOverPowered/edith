//! What `edith serve` is doing, for a monitor, in $XDG_RUNTIME_DIR/edith-<port>.json (or /tmp), without any text of the
//! conversations. The file stays when the server ends: whoever reads it checks that `pid` is alive.
const std = @import("std");
const c = @import("vk.zig").c;

const every = 0.5; // seconds

pub const State = enum { waiting, reading, writing, searching };

/// An identifier that came in a header: only the characters of one, and no more than fit.
pub const Name = struct {
    b: [64]u8 = undefined,
    n: u8 = 0,

    pub fn of(s: []const u8) Name {
        var x = Name{};
        for (s) |ch| if (x.n < x.b.len and (std.ascii.isAlphanumeric(ch) or std.mem.findScalar(u8, "-_.:", ch) != null)) {
            x.b[x.n] = ch;
            x.n += 1;
        };
        return x;
    }
};

/// A request, or the sum of all.
pub const Line = struct {
    session: Name = .{},
    agent: Name = .{},
    state: ?State = null, // the last one that was seen
    since: f64 = 0,
    prompt: u64 = 0,
    cached: u64 = 0,
    read: u64 = 0, // of the prompt, what was cached included
    gen: u64 = 0,
    read_s: f64 = 0,
    write_s: f64 = 0, // two that write at once count the same time
    cycles: u64 = 0,
    drafted: u64 = 0, // tokens proposed and verified: with several ways to go on, most are the ones not taken
    accepted: u64 = 0,

    const sums = [_][]const u8{ "prompt", "cached", "read", "gen", "read_s", "write_s", "cycles", "drafted", "accepted" };

    fn add(t: *Line, x: *const Line) void {
        inline for (sums) |f| @field(t, f) += @field(x, f);
    }

    fn write(x: *const Line, w: *std.Io.Writer) !void {
        try w.print("\"session\":\"{s}\",\"agent\":\"{s}\",\"state\":\"{s}\",\"since\":{d:.3},", .{ x.session.b[0..x.session.n], x.agent.b[0..x.agent.n], @tagName(x.state orelse .waiting), x.since });
        try x.numbers(w);
    }

    fn numbers(x: *const Line, w: *std.Io.Writer) !void {
        inline for (sums, 0..) |f, i| {
            const v = @field(x, f);
            try w.print((if (i == 0) "" else ",") ++ "\"" ++ f ++ "\":" ++ (if (@TypeOf(v) == f64) "{d:.3}" else "{d}"), .{v});
        }
    }
};

const Done = struct { line: Line, finish: []const u8 };

pub const Cache = struct { used_mib: u64 = 0, limit_mib: u64 = 0 };

pub const Stats = struct {
    port: u16 = 0, // 0: there is no file
    ctx: u32 = 0,
    started: f64 = 0,
    requests: u64 = 0,
    errors: u64 = 0,
    total: Line = .{}, // of the requests that ended
    hist: [32]Done = undefined,
    ended: usize = 0,
    changed: bool = true,
    last: f64 = 0,
    buf: [1 << 16]u8 = undefined,

    pub fn open(s: *Stats, port: u16, ctx: u32) void {
        const dir: []const u8 = if (std.c.getenv("XDG_RUNTIME_DIR")) |d| std.mem.span(d) else "/tmp";
        _ = std.fmt.bufPrintSentinel(&path, "{s}/edith-{d}.json", .{ dir, port }, 0) catch return;
        _ = std.fmt.bufPrintSentinel(&tmp, "{s}/.edith-{d}.json", .{ dir, port }, 0) catch return;
        s.port = port;
        s.ctx = ctx;
        s.started = wall();
    }

    pub fn finished(s: *Stats, line: Line, finish: []const u8) void {
        s.total.add(&line);
        s.hist[s.ended % s.hist.len] = .{ .line = line, .finish = finish };
        s.ended += 1;
        s.changed = true;
    }

    pub fn due(s: *const Stats, t: f64) bool {
        return s.port != 0 and (s.changed or t - s.last >= every);
    }

    /// `t`: the monotonic clock of `due`.
    pub fn save(s: *Stats, t: f64, jobs: []const *const Line, cache: Cache) void {
        s.last = t;
        s.changed = false;
        var w: std.Io.Writer = .fixed(&s.buf);
        s.write(&w, jobs, cache) catch return;
        const fd = c.open(&tmp, c.O_WRONLY | c.O_CREAT | c.O_TRUNC | c.O_CLOEXEC, @as(c_uint, 0o600));
        if (fd < 0) return;
        const all = c.write(fd, w.buffered().ptr, w.end) == @as(isize, @intCast(w.end));
        _ = c.close(fd);
        if (all) _ = c.rename(&tmp, &path);
    }

    fn write(s: *const Stats, w: *std.Io.Writer, jobs: []const *const Line, cache: Cache) !void {
        try w.print("{{\"v\":1,\"pid\":{d},\"name\":\"Muse Glimmer 1.5 30B\",\"ctx\":{d},\"started\":{d:.3},\"now\":{d:.3},\"requests\":{d},\"errors\":{d},\"jobs\":[", .{ c.getpid(), s.ctx, s.started, wall(), s.requests, s.errors });
        var total = s.total;
        for (jobs, 0..) |x, i| {
            total.add(x);
            try w.writeAll(if (i == 0) "{" else ",{");
            try x.write(w);
            try w.writeByte('}');
        }
        try w.writeAll("],\"total\":{");
        try total.numbers(w);
        try w.print("}},\"cache\":{{\"used_mib\":{d},\"limit_mib\":{d}}},\"hist\":[", .{ cache.used_mib, cache.limit_mib });
        const n = @min(s.ended, s.hist.len);
        for (s.ended - n..s.ended, 0..) |k, i| { // the oldest first
            const d = &s.hist[k % s.hist.len];
            try w.writeAll(if (i == 0) "{" else ",{");
            try d.line.write(w);
            try w.print(",\"finish\":\"{s}\"}}", .{d.finish});
        }
        try w.writeAll("]}\n");
    }
};

var path: [256:0]u8 = @splat(0);
var tmp: [256:0]u8 = @splat(0);

pub fn wall() f64 {
    var ts: c.struct_timespec = undefined;
    _ = c.clock_gettime(c.CLOCK_REALTIME, &ts);
    return @as(f64, @floatFromInt(ts.tv_sec)) + @as(f64, @floatFromInt(ts.tv_nsec)) * 1e-9;
}

test "the file is JSON with everything a monitor reads" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const s = try arena.allocator().create(Stats);
    s.* = .{ .port = 8000, .ctx = 262144, .requests = 41 };
    const x = Line{ .session = .of("ab\"\\\n-1" ++ @as([80]u8, @splat('z'))), .state = .reading, .prompt = 100, .read = 60, .gen = 1, .read_s = 0.5 };
    for (0..40) |i| s.finished(.{ .cycles = i, .gen = 2, .prompt = 10 }, "end_turn");
    var w: std.Io.Writer = .fixed(&s.buf);
    try s.write(&w, &.{&x}, .{ .used_mib = 5, .limit_mib = 8192 });
    const v = (try std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), w.buffered(), .{})).object;
    const j = v.get("jobs").?.array.items[0].object;
    try std.testing.expectEqualStrings("ab-1" ++ @as([60]u8, @splat('z')), j.get("session").?.string);
    try std.testing.expectEqualStrings("reading", j.get("state").?.string);
    try std.testing.expectEqual(60, j.get("read").?.integer);
    try std.testing.expectEqual(81, v.get("total").?.object.get("gen").?.integer); // the ones that ended and this one
    try std.testing.expectEqual(60, v.get("total").?.object.get("read").?.integer); // and not the prompt it has yet to read
    const h = v.get("hist").?.array.items;
    try std.testing.expect(h.len == 32 and h[0].object.get("cycles").?.integer == 8 and h[31].object.get("cycles").?.integer == 39);
    // the longest it can be fits
    const long = Line{ .session = .of(&@as([64]u8, @splat('s'))), .agent = .of(&@as([64]u8, @splat('a'))), .since = 1e10, .prompt = 1 << 40, .cached = 1 << 40, .read = 1 << 40, .gen = 1 << 40, .read_s = 1e9, .write_s = 1e9, .cycles = 1 << 40, .drafted = 1 << 40, .accepted = 1 << 40 };
    for (0..32) |_| s.finished(long, "model_context_window_exceeded");
    w = .fixed(&s.buf);
    try s.write(&w, &@as([32]*const Line, @splat(&long)), .{});
}
