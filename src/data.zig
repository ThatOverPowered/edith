//! What the window shows: Edith's state file, and the machine's counters from sysfs and /proc. Everything is read only.
const std = @import("std");
const c = @import("c");
const lang = @import("lang.zig");

pub const State = enum { waiting, reading, writing, searching };

/// A request in progress or finished, or the sums over all of them. Times in seconds.
pub const Job = struct {
    id: u64 = 0,
    session: []const u8 = "",
    agent: []const u8 = "",
    state: State = .waiting,
    since: f64 = 0,
    prompt: u64 = 0,
    cached: u64 = 0,
    read: u64 = 0, // of the prompt, what was cached included
    gen: u64 = 0,
    read_s: f64 = 0,
    write_s: f64 = 0,
    cycles: u64 = 0, // passes over the model while writing
    drafted: u64 = 0, // tokens proposed: with several ways to go on, most are the ones not taken
    accepted: u64 = 0,
    finish: []const u8 = "",
};

pub const Stats = struct {
    pid: c.pid_t = 0,
    name: []const u8 = "",
    ctx: u64 = 0,
    started: f64 = 0,
    now: f64 = 0,
    requests: u64 = 0,
    errors: u64 = 0,
    jobs: []const Job = &.{},
    total: Job = .{}, // with the ones in progress
    cache: struct { used_mib: u64 = 0, limit_mib: u64 = 0 } = .{},
    hist: []const Job = &.{}, // the oldest first
};

/// Whether Edith should have written since: with something to read or to write, it does twice a second.
pub fn stuck(s: Stats, now: f64) bool {
    return now - s.now >= 3 and working(s);
}

fn working(s: Stats) bool {
    for (s.jobs) |j| if (j.state == .reading or j.state == .writing) return true;
    return false;
}

/// Edith's state, or null without one: not running, or a version that does not write it.
pub fn stats(a: std.mem.Allocator, port: u16) ?Stats {
    const dir: []const u8 = if (c.getenv("XDG_RUNTIME_DIR")) |d| std.mem.span(d) else "/tmp";
    const text = file(a, std.fmt.allocPrintSentinel(a, "{s}/edith-{d}.json", .{ dir, port }, 0) catch return null) orelse return null;
    const s = std.json.parseFromSliceLeaky(Stats, a, text, .{ .ignore_unknown_fields = true }) catch return null;
    return if (s.pid > 0 and c.kill(s.pid, 0) == 0) s else null; // one that died left its file behind
}

fn file(a: std.mem.Allocator, path: [:0]const u8) ?[]const u8 {
    const fd = c.open(path.ptr, c.O_RDONLY | c.O_CLOEXEC);
    if (fd < 0) return null;
    defer _ = c.close(fd);
    const buf = a.alloc(u8, 256 << 10) catch return null;
    const n = c.read(fd, buf.ptr, buf.len);
    return if (n > 0) buf[0..@intCast(n)] else null;
}

/// A file of sysfs or /proc, open for as long as the program runs: a value is one read.
const Counter = struct {
    fd: c_int = -1,

    fn open(path: [:0]const u8) Counter {
        return .{ .fd = c.open(path.ptr, c.O_RDONLY | c.O_CLOEXEC) };
    }

    fn text(s: Counter, buf: []u8) []const u8 {
        const n = c.pread(s.fd, buf.ptr, buf.len, 0);
        return if (n > 0) buf[0..@intCast(n)] else "";
    }

    fn value(s: Counter) ?u64 {
        var buf: [32]u8 = undefined;
        return std.fmt.parseInt(u64, std.mem.trim(u8, s.text(&buf), " \n"), 10) catch null;
    }
};

pub const Machine = struct {
    gpu: ?struct { busy: Counter, vram: Counter, vram_total: u64, temp: Counter, power: Counter } = null,
    stat: Counter,
    mem: Counter,
    prev: [2]u64 = .{ 0, 0 }, // idle and total ticks of the CPU
    slow: [3]u64 = .{ 0, 0, 0 }, // load, temperature and power: asking the driver is most of what this program costs
    n: u32 = 0,

    pub const Sample = struct {
        gpu: ?struct { busy: u64, vram: u64, vram_total: u64, temp: u64, power: u64 } = null, // %, bytes, °C and W
        cpu: ?u64 = null, // %
        mem: u64 = 0, // bytes
        mem_total: u64 = 0,
    };

    pub fn open() Machine {
        var m: Machine = .{ .stat = .open("/proc/stat"), .mem = .open("/proc/meminfo") };
        for (0..8) |i| {
            var buf: [128]u8 = undefined;
            const dev = std.fmt.bufPrint(&buf, "/sys/class/drm/card{d}/device", .{i}) catch unreachable;
            const size = at(dev, "mem_info_vram_total");
            defer _ = c.close(size.fd);
            const total = size.value() orelse continue;
            for (0..16) |h| { // its number changes from one boot to the next
                var hb: [160]u8 = undefined;
                const temp = at(std.fmt.bufPrint(&hb, "{s}/hwmon/hwmon{d}", .{ dev, h }) catch unreachable, "temp2_input"); // the hottest point
                if (temp.fd < 0) continue;
                const power = at(std.fmt.bufPrint(&hb, "{s}/hwmon/hwmon{d}", .{ dev, h }) catch unreachable, "power1_average");
                m.gpu = .{ .busy = at(dev, "gpu_busy_percent"), .vram = at(dev, "mem_info_vram_used"), .vram_total = total, .temp = temp, .power = power };
                return m;
            }
        }
        return m;
    }

    fn at(dir: []const u8, name: []const u8) Counter {
        var buf: [256]u8 = undefined;
        return .open(std.fmt.bufPrintSentinel(&buf, "{s}/{s}", .{ dir, name }, 0) catch unreachable);
    }

    pub fn sample(m: *Machine) Sample {
        var out: Sample = .{};
        if (m.gpu) |g| {
            // the three together, because the driver answers them all for the price of one
            if (m.n % 4 == 0) m.slow = .{ g.busy.value() orelse 0, (g.temp.value() orelse 0) / 1000, (g.power.value() orelse 0) / 1_000_000 };
            m.n +%= 1;
            out.gpu = .{ .busy = m.slow[0], .vram = g.vram.value() orelse 0, .vram_total = g.vram_total, .temp = m.slow[1], .power = m.slow[2] };
        }
        var buf: [4096]u8 = undefined;
        const cur = cpuTicks(m.stat.text(&buf));
        if (m.prev[1] > 0 and cur[1] > m.prev[1]) out.cpu = 100 - 100 * (cur[0] -| m.prev[0]) / (cur[1] - m.prev[1]);
        m.prev = cur;
        const mem = m.mem.text(&buf);
        out.mem_total = field(mem, "MemTotal:");
        out.mem = out.mem_total -| field(mem, "MemAvailable:");
        return out;
    }
};

fn cpuTicks(text: []const u8) [2]u64 {
    var it = std.mem.tokenizeScalar(u8, text[0 .. std.mem.findScalar(u8, text, '\n') orelse text.len], ' ');
    _ = it.next();
    var out: [2]u64 = .{ 0, 0 };
    var i: usize = 0;
    while (it.next()) |t| : (i += 1) {
        const v = std.fmt.parseInt(u64, t, 10) catch 0;
        if (i == 3 or i == 4) out[0] += v; // idle and waiting for the disk
        if (i < 8) out[1] += v; // the guests' time is already in user
    }
    return out;
}

/// Bytes of a line of /proc/meminfo.
fn field(text: []const u8, name: []const u8) u64 {
    const i = std.mem.find(u8, text, name) orelse return 0;
    var it = std.mem.tokenizeAny(u8, text[i + name.len ..], " \n");
    return 1024 * (std.fmt.parseInt(u64, it.next() orelse "", 10) catch 0);
}

/// What Claude Code calls each agent: the description of its task, from the file it keeps next to the agent's transcript.
pub const Names = struct {
    map: std.StringHashMapUnmanaged([]const u8) = .empty,

    /// Looks for the agents it does not know yet, until their request ends.
    pub fn learn(n: *Names, gpa: std.mem.Allocator, a: std.mem.Allocator, s: Stats) !void {
        for ([_][]const Job{ s.jobs, s.hist }, 0..) |list, ended| for (list) |j| {
            if (j.agent.len == 0 or n.map.contains(j.agent)) continue;
            const s1 = describe(a, j.agent) orelse if (ended == 1) nameless(a, j.agent) else continue;
            try n.map.put(gpa, try gpa.dupe(u8, j.agent), try gpa.dupe(u8, s1));
        };
    }

    pub fn nameless(a: std.mem.Allocator, id: []const u8) []const u8 {
        return lang.fmt(a, "Agent {s}", "Agente {s}", .{id[0..@min(4, id.len)]});
    }

    fn describe(a: std.mem.Allocator, id: []const u8) ?[]const u8 {
        const own = c.getenv("CLAUDE_CONFIG_DIR"); // without it, any configuration of the user: ~/.claude, ~/.claude-edith...
        const dir = std.mem.span(own orelse c.getenv("HOME") orelse return null);
        const pattern = std.fmt.allocPrintSentinel(a, "{s}{s}/projects/*/*/subagents/agent-{s}.meta.json", .{ dir, if (own == null) "/.claude*" else "", id }, 0) catch return null;
        var g: c.glob_t = undefined;
        if (c.glob(pattern.ptr, 0, null, &g) != 0) return null;
        defer c.globfree(&g);
        const text = file(a, std.mem.span(g.gl_pathv[0])) orelse return null;
        const meta = std.json.parseFromSliceLeaky(struct { description: []const u8 = "" }, a, text, .{ .ignore_unknown_fields = true }) catch return null;
        if (meta.description.len == 0 or !std.unicode.utf8ValidateSlice(meta.description)) return null;
        const out = a.dupe(u8, meta.description) catch return null;
        for (out) |*ch| if (ch.* < ' ') {
            ch.* = ' ';
        };
        return out;
    }
};

/// Tokens per second over the last minute, one value a second.
pub const Rate = struct {
    past: [60]f32 = @splat(0), // the newest last
    prev: ?struct { pid: c.pid_t, gen: u64, now: f64 } = null,

    /// `secs`: since the last time, which is long after the window was out of sight.
    pub fn add(r: *Rate, s: ?Stats, now: f64, secs: f64) void {
        var busy = false;
        var v: f32 = 0;
        if (s) |x| {
            const gen = x.total.gen;
            for (x.jobs) |j| busy = busy or j.state == .writing;
            busy = busy and !stuck(x, now);
            if (r.prev) |p| if (p.pid == x.pid) {
                // the file did not change: the same pace if something is being written, and nothing if not
                v = if (x.now > p.now) @floatCast(@as(f64, @floatFromInt(gen -| p.gen)) / (x.now - p.now)) else if (busy) r.past[r.past.len - 1] else 0;
            };
            // with nothing to do, or only searches, the file stays as it was: the pace of what comes next leaves that time out
            if (r.prev == null) for (x.jobs) |j| if (j.state == .writing and j.write_s > 0) {
                v += @floatCast(@as(f64, @floatFromInt(j.gen)) / j.write_s); // the window has just opened: its pace so far
            };
            r.prev = .{ .pid = x.pid, .gen = gen, .now = if (working(x)) x.now else @max(x.now, now) };
        } else r.prev = null;
        const n: usize = @intFromFloat(std.math.clamp(@round(secs), 1, @as(f64, r.past.len)));
        std.mem.copyForwards(f32, r.past[0 .. r.past.len - n], r.past[n..]);
        @memset(r.past[r.past.len - n ..], 0);
        r.past[r.past.len - 1] = v;
    }

    /// The pace now: the mean of three seconds, because with several conversations the GPU goes from one to another.
    pub fn pace(r: *const Rate) f32 {
        const three = r.past[r.past.len - 3 ..];
        const from: usize = if (three[0] > 0) 0 else if (three[1] > 0) 1 else 2; // the ones since it began
        var sum: f32 = 0;
        for (three[from..]) |v| sum += v;
        return sum / @as(f32, @floatFromInt(3 - from));
    }
};

test "counters of /proc" {
    try std.testing.expectEqual([2]u64{ 60, 118 }, cpuTicks("cpu  10 1 20 50 10 3 4 20 7 0\ncpu0 1 1 1 1\n"));
    try std.testing.expectEqual(32 * 1024, field("MemTotal:    64 kB\nMemAvailable:    32 kB\n", "MemAvailable:"));
    try std.testing.expectEqual(0, field("MemTotal: 64 kB\n", "MemAvailable:"));
}

test "the pace: held while the file stays the same, not diluted by the time idle, zero when stuck or restarted" {
    var r: Rate = .{};
    const busy = [_]Job{.{ .state = .writing }};
    const last = struct {
        fn f(x: *const Rate) f32 {
            return x.past[x.past.len - 1];
        }
    }.f;
    r.add(.{ .pid = 1, .now = 10, .jobs = &busy, .total = .{ .gen = 100 } }, 10, 1);
    try std.testing.expectEqual(0, last(&r));
    r.add(.{ .pid = 1, .now = 10.5, .jobs = &busy, .total = .{ .gen = 150 } }, 11, 1);
    try std.testing.expectEqual(100, last(&r));
    r.add(.{ .pid = 1, .now = 10.5, .jobs = &busy, .total = .{ .gen = 150 } }, 12, 1);
    try std.testing.expectEqual(100, last(&r));
    try std.testing.expectEqual(100, r.pace());
    r.add(.{ .pid = 1, .now = 10.5, .jobs = &busy, .total = .{ .gen = 150 } }, 14, 1); // 3.5 s without a word
    try std.testing.expectEqual(0, last(&r));
    r.add(.{ .pid = 1, .now = 14.5, .total = .{ .gen = 150 } }, 15, 1);
    r.add(.{ .pid = 1, .now = 14.5, .jobs = &.{.{ .state = .searching }}, .total = .{ .gen = 150 } }, 600, 1); // only a search
    r.add(.{ .pid = 1, .now = 601, .jobs = &busy, .total = .{ .gen = 250 } }, 601, 1);
    try std.testing.expectEqual(100, last(&r));
    r.add(.{ .pid = 1, .now = 621, .jobs = &busy, .total = .{ .gen = 2250 } }, 621, 20); // out of sight for a while
    try std.testing.expectEqual(100, last(&r));
    try std.testing.expectEqual([2]f32{ 100, 0 }, r.past[r.past.len - 21 ..][0..2].*);
    r.add(.{ .pid = 2, .now = 622, .total = .{ .gen = 5000 } }, 622, 1);
    try std.testing.expectEqual(0, last(&r));
}

test "a state file: read while its process lives" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    _ = c.setenv("XDG_RUNTIME_DIR", "/tmp", 1);
    const path = "/tmp/edith-65001.json";
    defer _ = c.unlink(path);
    for ([_]c.pid_t{ c.getpid(), std.math.maxInt(c.pid_t) }, [_]bool{ true, false }) |pid, lives| {
        const f = c.fopen(path, "w") orelse return error.CannotWrite;
        _ = c.fprintf(f, "{\"v\":9,\"pid\":%d,\"new\":[],\"jobs\":[{\"state\":\"reading\",\"read\":7}]}", pid);
        _ = c.fclose(f);
        const s = stats(a, 65001);
        try std.testing.expectEqual(lives, s != null);
        if (s) |x| try std.testing.expectEqual(7, x.jobs[0].read);
    }
    try std.testing.expectEqual(null, stats(a, 65002));
}

test "the name of an agent: in the configuration that is told, or in any of the user's" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const root = "/tmp/edith-monitor-test";
    const dir = root ++ "/.claude-x/projects/p/s/subagents";
    try std.testing.expectEqual(0, c.system("rm -rf " ++ root ++ " && mkdir -p " ++ dir));
    defer _ = c.system("rm -rf " ++ root);
    const f = c.fopen(dir ++ "/agent-a1.meta.json", "w") orelse return error.CannotWrite;
    _ = c.fputs("{\"agentType\":\"x\",\"description\":\"Menu\\ntests\"}", f);
    _ = c.fclose(f);
    _ = c.unsetenv("CLAUDE_CONFIG_DIR");
    _ = c.setenv("HOME", root, 1);
    try std.testing.expectEqualStrings("Menu tests", Names.describe(a, "a1").?);
    try std.testing.expectEqual(null, Names.describe(a, "a2"));
    _ = c.setenv("CLAUDE_CONFIG_DIR", root ++ "/.claude-x", 1);
    try std.testing.expectEqualStrings("Menu tests", Names.describe(a, "a1").?);
    _ = c.setenv("CLAUDE_CONFIG_DIR", root, 1);
    try std.testing.expectEqual(null, Names.describe(a, "a1"));
}

test "a file that Edith wrote: every field has the name it is looked for by" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const s = try std.json.parseFromSliceLeaky(Stats, arena.allocator(), @embedFile("testdata/edith-state.json"), .{ .ignore_unknown_fields = true });
    inline for (.{ "pid", "ctx", "started", "now", "requests" }) |f| try std.testing.expect(@field(s, f) > 0);
    try std.testing.expect(s.name.len > 0 and s.cache.used_mib > 0 and s.cache.limit_mib >= s.cache.used_mib and s.hist.len == 32);
    const t = s.total;
    inline for (.{ "prompt", "cached", "read", "gen", "read_s", "write_s", "cycles", "drafted", "accepted" }) |f| try std.testing.expect(@field(t, f) > 0);
    try std.testing.expect(t.cached < t.read and t.read < t.prompt and t.accepted < t.drafted); // one was cancelled halfway through its prompt
    for (s.hist) |j| try std.testing.expect(j.finish.len > 0 and j.read <= j.prompt);
}
