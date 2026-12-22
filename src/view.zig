//! The three pages of the window: a summary with as few figures as possible, the performance, and the conversations.
//! One job per colour: `accent` is Edith at work, `warn` is something to look at, and both always come with words.
const std = @import("std");
const c = @import("c");
const data = @import("data.zig");
const draw = @import("draw.zig");
const lang = @import("lang.zig");
const tr = lang.tr;

// dark, because it sits next to the terminals and the editor of whoever uses Claude Code
const bg = 0x1c1e20;
const text = 0xe4e5e2;
const muted = 0xa0a4a3;
const track = 0x6b6f71; // 3:1 with the background: it says where 100 % is
const rule = 0x303437;
const accent = 0x9cc2a5;
const warn = 0xe0ad6b;

const u = 8; // the spacing scale: every gap is a multiple
const row = 3 * u;
const max_w = 80 * u;

/// The desktop's own typeface, so that the window looks like one of its programs.
pub const Fonts = struct {
    big: draw.Font,
    body: draw.Font,
    strong: draw.Font,

    pub fn open(gpa: std.mem.Allocator) !Fonts {
        var ft: c.FT_Library = undefined;
        if (c.FT_Init_FreeType(&ft) != 0) return error.NoFont;
        return .{ .big = try .open(gpa, ft, "sans:light", 44), .body = try .open(gpa, ft, "sans", 14), .strong = try .open(gpa, ft, "sans:medium", 15) };
    }
};

/// The size to begin with, and the smallest one: the words need it.
pub const size = [2]i32{ 440, 480 };

pub const Page = enum {
    summary,
    performance,
    activity,

    const count: i32 = std.enums.values(Page).len;

    fn title(s: Page) []const u8 {
        return switch (s) {
            .summary => tr("Summary", "Resumen"),
            .performance => tr("Performance", "Rendimiento"),
            .activity => tr("Activity", "Actividad"),
        };
    }

    /// The page `by` places to the right, starting again at the end.
    pub fn turn(s: Page, by: i32) Page {
        return @fromBackingInt(@intCast(@mod(@as(i32, @backingInt(s)) + by, count)));
    }
};

const band = 6 * u; // of the tabs, at the bottom

/// The page whose tab is at a point of the window.
pub fn tab(f: *Fonts, h: i32, x: i32, y: i32) ?Page {
    if (y < h - band or y >= h) return null;
    var at: i32 = 2 * u; // each one reaches halfway to the next
    for (std.enums.values(Page)) |page| {
        const w = f.body.width(page.title()) + 2 * u;
        if (x >= at and x < at + w) return page;
        at += w;
    }
    return null;
}

pub const Input = struct {
    page: Page,
    hot: ?Page = null, // the pointer is on its tab
    focus: bool = false, // the keyboard is on the window
    stats: ?data.Stats,
    machine: data.Machine.Sample,
    rate: *const data.Rate,
    names: *const data.Names,
    port: u16,
    now: f64,
};

const Panel = struct {
    a: std.mem.Allocator,
    cv: draw.Canvas,
    f: *Fonts,
    names: *const data.Names,
    several: bool, // Claude Code sessions
    x0: i32,
    x1: i32,
    y: i32, // baseline of the next line

    fn fmt(p: *Panel, comptime f: []const u8, args: anytype) []const u8 {
        return std.fmt.allocPrint(p.a, f, args) catch "";
    }

    /// The same in the language of the window.
    fn say(p: *Panel, comptime en: []const u8, comptime es: []const u8, args: anytype) []const u8 {
        return lang.fmt(p.a, en, es, args);
    }

    fn left(p: *Panel, x: i32, s: []const u8, color: u32) void {
        _ = p.cv.text(&p.f.body, x, p.y, s, color);
    }

    fn right(p: *Panel, x: i32, s: []const u8, color: u32) void {
        p.cv.textRight(&p.f.body, x, p.y, s, color);
    }

    /// A heading, with a line above unless it is the first thing on the page.
    fn section(p: *Panel, heading: []const u8) void {
        if (p.y > 5 * u) {
            p.cv.rect(p.x0, p.y, p.x1 - p.x0, 1, rule);
            p.y += 4 * u;
        }
        _ = p.cv.text(&p.f.strong, p.x0, p.y, heading, text);
        p.y += row;
    }

    fn more(p: *Panel, n: usize) void {
        p.left(p.x0, p.say("and {d} more", "y {d} más", .{n}), muted);
        p.y += row;
    }

    fn endSection(p: *Panel) void {
        p.y -= u;
    }

    /// Label, value and, if there is one, a bar with its share between them.
    fn line(p: *Panel, label: []const u8, value: []const u8, share: ?f64, color: u32) void {
        p.left(p.x0, label, muted);
        p.right(p.x1, value, if (color == warn) warn else text);
        if (share) |s| p.bar(p.x0 + 9 * u, p.x1 - 25 * u, s, color);
        p.y += row;
    }

    fn bar(p: *Panel, x0: i32, x1: i32, share: f64, color: u32) void {
        const w = x1 - x0;
        if (w <= 0) return;
        p.cv.rect(x0, p.y - u + 3, w, 1, track);
        p.cv.rect(x0, p.y - u + 2, @intFromFloat(@as(f64, @floatFromInt(w)) * std.math.clamp(share, 0, 1)), 3, color);
    }
};

pub fn render(a: std.mem.Allocator, cv: draw.Canvas, f: *Fonts, in: Input) void {
    cv.rect(0, 0, cv.w, cv.h, bg);
    var p: Panel = .{ .a = a, .cv = cv, .f = f, .x0 = 3 * u, .x1 = @min(cv.w, max_w) - 3 * u, .y = 5 * u, .names = in.names, .several = if (in.stats) |s| severalSessions(s) else false };
    if (in.stats) |s| switch (in.page) {
        .summary => summary(&p, in, s),
        .performance => performance(&p, in, s),
        .activity => activity(&p, in, s),
    } else return off(&p, in); // one page is all there is

    cv.rect(0, cv.h - band, cv.w, band, bg); // if the compositor makes it smaller than it can be, the tabs still show
    p.y = cv.h - 3 * u;
    var x = p.x0;
    for (std.enums.values(Page)) |page| {
        const end = cv.text(&f.body, x, p.y, page.title(), if (page == in.page or page == in.hot) text else muted);
        if (page == in.page) cv.rect(x, p.y + 5, end - x, if (in.focus) 2 else 1, accent);
        x = end + 2 * u;
    }
}

/// What Edith is doing, for the largest text of the page: a pace, or a word if there is none.
const Doing = struct { big: []const u8, word: ?[]const u8 = null };

fn doing(p: *Panel, in: Input) Doing {
    const s = in.stats orelse return .{ .big = tr("Not running", "Apagada") };
    var n: [4]usize = @splat(0);
    var read: [2]f64 = .{ 0, 0 }; // tokens and seconds of the GPU, which goes from one to another
    for (s.jobs) |j| {
        n[@backingInt(j.state)] += 1;
        if (j.state == .reading) read = .{ read[0] + @as(f64, @floatFromInt(j.read -| j.cached)), read[1] + j.read_s };
    }
    if (data.stuck(s, in.now)) return .{ .big = tr("Not responding", "Sin respuesta") };
    const waiting, const reading, const writing, const searching = n;
    if (writing > 0) return .{ .big = num(p.a, in.rate.pace(), 0), .word = tr("writing", "escribiendo") };
    if (reading > 0) return if (read[1] < 1) .{ .big = tr("Reading", "Leyendo") } else .{ .big = num(p.a, div(read[0], read[1]), 0), .word = tr("reading", "leyendo") }; // less than a second says little
    return .{ .big = if (searching > 0) tr("Searching", "Buscando") else if (waiting > 0) tr("Queued", "En cola") else tr("Idle", "En reposo") };
}

fn headline(p: *Panel, d: Doing) void {
    const end = p.cv.text(&p.f.big, p.x0, p.y, d.big, text);
    if (d.word) |w| {
        p.left(end + u, "tok/s", muted);
        p.right(p.x1, w, accent);
    }
}

/// The pace of the last minute, one bar a second, on the line of `y`.
fn chart(p: *Panel, rate: *const data.Rate) void {
    var top: f32 = 1;
    for (rate.past) |v| top = @max(top, v);
    const w: usize = @intCast(p.x1 - p.x0 + 1);
    for (rate.past, 0..) |v, i| {
        const x: i32, const next: i32 = .{ @intCast(w * i / rate.past.len), @intCast(w * (i + 1) / rate.past.len) };
        const h: i32 = @max(1, @as(i32, @intFromFloat(@round(v / top * 5 * u))));
        p.cv.rect(p.x0 + x, p.y - h + 1, next - x - 1, h, if (v > 0) accent else rule);
    }
}

fn summary(p: *Panel, in: Input, s: data.Stats) void {
    p.y = 8 * u;
    headline(p, doing(p, in));
    p.y += 8 * u;
    chart(p, in.rate);
    p.y += 5 * u;
    const floor = p.cv.h - band - 7 * u; // the line of the gauges
    const failed = s.hist.len > 0 and std.mem.eql(u8, s.hist[s.hist.len - 1].finish, "error");
    const room: usize = @intCast(@max(0, @divTrunc(floor - 5 * u - p.y, row) + 1 - @as(i32, @intFromBool(failed))));
    const shown = if (s.jobs.len > room) room -| 1 else s.jobs.len;
    for (s.jobs[0..shown]) |j| {
        const x = p.x1 - 10 * u;
        p.left(p.x0, name(p, j, x - p.x0 - if (j.state == .reading) @as(i32, 9 * u) else u), if (j.state == .waiting) muted else text);
        switch (j.state) {
            .writing => if (s.jobs.len > 1) p.right(p.x1, num(p.a, speed(j), 0), accent), // alone, it goes at the pace above
            .reading => {
                p.right(x - u, tr("reading", "leyendo"), accent);
                p.bar(x, p.x1, div(@floatFromInt(j.read), @floatFromInt(j.prompt)), accent);
            },
            .searching => p.right(p.x1, tr("on the web", "en la web"), accent),
            .waiting => p.right(p.x1, tr("queued", "en cola"), muted),
        }
        p.y += row;
    }
    if (shown < s.jobs.len and room > 0) p.more(s.jobs.len - shown);
    if (failed) p.left(p.x0, tr("The last request failed. The server says why.", "La última petición falló. El servidor dice por qué."), warn);

    p.y = floor;
    gauges(p, in.machine);
    p.y += 5 * u;
    const t = s.total;
    if (t.read > 0) p.left(p.x0, p.say("{s}Cache {s}%", "{s}Caché {s} %", .{ if (t.cycles > 0) p.say("Draft {s} per pass · ", "Borrador {s} por pasada · ", .{num(p.a, perPass(t), 1)}) else "", num(p.a, 100 * hits(t), 0) }), muted);
}

fn off(p: *Panel, in: Input) void {
    p.y = 8 * u;
    headline(p, doing(p, in));
    p.y += 5 * u;
    p.left(p.x0, p.say("There is no Edith on port {d}.", "No hay ninguna Edith en el puerto {d}.", .{in.port}), muted);
    p.y += row;
    p.left(p.x0, tr("Start the server and it will show here.", "Arranca el servidor y aparecerá aquí."), muted);
    p.y += 3 * u;
    machine(p, in.machine);
}

/// The machine in four bars. Their names are enough, until one needs a look.
fn gauges(p: *Panel, m: data.Machine.Sample) void {
    const all = [_]Gauge{ vram(m), gpu(p, m), ram(m), cpu(m) };
    const w = @divTrunc(p.x1 - p.x0 - 6 * u, @as(i32, all.len));
    var x = p.x0;
    for (all) |g| {
        const color: u32 = if (g.trouble != null) warn else muted;
        p.left(x, g.trouble orelse g.label, color);
        p.y += 2 * u;
        p.bar(x, x + w, g.share, if (g.trouble != null) warn else accent);
        p.y -= 2 * u;
        x += w + 2 * u;
    }
}

/// A share of something, and the words that take the place of its name when it needs a look.
const Gauge = struct { label: []const u8, share: f64, trouble: ?[]const u8 = null };

fn vram(m: data.Machine.Sample) Gauge {
    const g = m.gpu orelse return .{ .label = "VRAM", .share = 0 };
    const low = g.vram_total -| g.vram < 256 << 20; // past this, the driver starts to move Edith out
    return .{ .label = "VRAM", .share = div(@floatFromInt(g.vram), @floatFromInt(g.vram_total)), .trouble = if (low) tr("VRAM full", "VRAM llena") else null };
}

fn gpu(p: *Panel, m: data.Machine.Sample) Gauge {
    const g = m.gpu orelse return .{ .label = "GPU", .share = 0 };
    return .{ .label = "GPU", .share = @as(f64, @floatFromInt(g.busy)) / 100, .trouble = if (g.temp >= 105) p.fmt("GPU {d} °C", .{g.temp}) else null };
}

fn ram(m: data.Machine.Sample) Gauge {
    return .{ .label = "RAM", .share = div(@floatFromInt(m.mem), @floatFromInt(m.mem_total)) };
}

fn cpu(m: data.Machine.Sample) Gauge {
    return .{ .label = "CPU", .share = @as(f64, @floatFromInt(m.cpu orelse 0)) / 100 };
}

/// Tokens written per pass over the model: what the speed of writing depends on.
fn perPass(t: data.Job) f64 {
    return div(@floatFromInt(t.gen), @floatFromInt(t.cycles));
}

/// Of the prompts, the share that did not have to be read again.
fn hits(t: data.Job) f64 {
    return div(@floatFromInt(t.cached), @floatFromInt(t.read));
}

fn performance(p: *Panel, in: Input, s: data.Stats) void {
    _ = p.cv.text(&p.f.strong, p.x0, p.y, s.name, text);
    p.y += row;
    p.left(p.x0, p.say("{d}K of context · up for {s}", "{d}K de contexto · encendida hace {s}", .{ s.ctx / 1024, span(p.a, in.now - s.started) }), muted);
    p.y += 2 * u;
    totals(p, s);
    machine(p, in.machine);
}

fn activity(p: *Panel, in: Input, s: data.Stats) void {
    p.y = 5 * u;
    if (s.jobs.len > 0) jobs(p, s, in.now);
    if (s.hist.len > 0) history(p, s) else if (s.jobs.len == 0) p.left(p.x0, tr("No requests yet. They will show here.", "Sin peticiones todavía. Aparecerán aquí."), muted);
}

/// What a window wider than the smallest one has to spare: it all goes to the names.
fn spare(p: *const Panel) i32 {
    return p.x1 - p.x0 - (size[0] - 6 * u);
}

const max_rows = 6;

fn jobs(p: *Panel, s: data.Stats, now: f64) void {
    p.section(tr("In progress", "En curso"));
    const shown = if (s.jobs.len > max_rows) max_rows - 1 else s.jobs.len;
    for (s.jobs[0..shown]) |j| {
        p.left(p.x0, name(p, j, 15 * u + spare(p)), text);
        const x = p.x0 + 16 * u + spare(p);
        const since = span(p.a, now - j.since);
        switch (j.state) {
            .writing => {
                p.left(x, tr("writing", "escribiendo"), accent);
                p.right(p.x1, p.fmt("{s} tokens · {s} tok/s", .{ num(p.a, @floatFromInt(j.gen), 0), num(p.a, speed(j), 0) }), text);
            },
            .reading => {
                const share = div(@floatFromInt(j.read), @floatFromInt(j.prompt));
                p.left(x, tr("reading", "leyendo"), accent);
                p.bar(x + 9 * u, p.x1 - 15 * u, share, accent);
                p.right(p.x1, p.say("{s}% of {s}", "{s} % de {s}", .{ num(p.a, 100 * share, 0), short(p.a, j.prompt) }), text);
            },
            .searching => {
                p.left(x, tr("searching the web", "buscando en la web"), accent);
                p.right(p.x1, since, text);
            },
            .waiting => {
                p.left(x, tr("queued", "en cola"), muted);
                p.right(p.x1, since, muted);
            },
        }
        p.y += row;
    }
    if (shown < s.jobs.len) p.more(s.jobs.len - shown);
    p.endSection();
}

fn totals(p: *Panel, s: data.Stats) void {
    const t = s.total;
    p.section(tr("Since it started", "Desde que arrancó"));
    p.line(tr("Writing", "Escritura"), if (t.gen == 0) "–" else p.fmt("{s} tokens · {s} tok/s", .{ short(p.a, t.gen), num(p.a, div(@floatFromInt(t.gen), t.write_s), 0) }), null, text);
    const new = t.read -| t.cached;
    p.line(tr("Reading", "Lectura"), if (new == 0) "–" else p.fmt("{s} tokens · {s} tok/s", .{ short(p.a, new), num(p.a, div(@floatFromInt(new), t.read_s), 0) }), null, text);
    if (t.cycles > 0) p.line(tr("Draft", "Borrador"), p.say("{s} per pass · {s}% accepted", "{s} por pasada · {s} % de acierto", .{ num(p.a, perPass(t), 1), num(p.a, 100 * div(@floatFromInt(t.accepted), @floatFromInt(t.drafted)), 0) }), null, text);
    p.line(tr("Cache", "Caché"), if (t.read == 0) "–" else p.say("{s}% reused", "{s} % reutilizado", .{num(p.a, 100 * hits(t), 0)}), hits(t), accent);
    const used, const limit = .{ @as(f64, @floatFromInt(s.cache.used_mib)) / 1024, @as(f64, @floatFromInt(s.cache.limit_mib)) / 1024 };
    p.line(tr("In RAM", "En RAM"), p.say("{s} of {s} GiB", "{s} de {s} GiB", .{ num(p.a, used, 1), num(p.a, limit, 1) }), div(used, limit), accent);
    p.line(tr("Requests", "Peticiones"), p.fmt("{s}{s}", .{ num(p.a, @floatFromInt(s.requests), 0), if (s.errors == 0) "" else p.say(" · {d} failed", " · {d} con error", .{s.errors}) }), null, text);
    p.endSection();
}

fn machine(p: *Panel, m: data.Machine.Sample) void {
    p.section(tr("Computer", "Equipo"));
    if (m.gpu) |g| {
        const v = vram(m);
        p.line(v.label, p.say("{s} of {s} GiB{s}", "{s} de {s} GiB{s}", .{ gib(p.a, g.vram), gib(p.a, g.vram_total), if (v.trouble != null) tr(", full", ", llena") else "" }), v.share, if (v.trouble != null) warn else accent);
        const b = gpu(p, m);
        p.line(b.label, p.say("{d}% · {d} °C{s} · {d} W", "{d} % · {d} °C{s} · {d} W", .{ g.busy, g.temp, if (b.trouble != null) tr(", hot", ", alta") else "", g.power }), b.share, if (b.trouble != null) warn else accent);
    } else p.line("GPU", tr("not found", "no se encuentra"), null, text);
    p.line("RAM", p.say("{s} of {s} GiB", "{s} de {s} GiB", .{ gib(p.a, m.mem), gib(p.a, m.mem_total) }), ram(m).share, accent);
    p.line("CPU", if (m.cpu) |v| p.say("{d}%", "{d} %", .{v}) else "", cpu(m).share, accent);
    p.endSection();
}

/// The last replies, the newest first, in whatever height is left.
fn history(p: *Panel, s: data.Stats) void {
    const end = p.cv.h - band - u;
    if (p.y + 4 * u + row > end) return;
    p.section(tr("Latest", "Últimas"));
    p.y -= row;
    const cols = [_]i32{ p.x1 - 28 * u, p.x1 - 20 * u, p.x1 - 8 * u, p.x1 };
    for (cols, [_][]const u8{ "prompt", tr("written", "escrito"), tr("per pass", "por pasada"), "tok/s" }) |x, h| p.right(x, h, muted);
    p.y += row;
    var i = s.hist.len;
    while (i > 0 and p.y <= end) {
        i -= 1;
        const j = s.hist[i];
        p.left(p.x0, name(p, j, 14 * u + spare(p)), text);
        p.right(cols[0], short(p.a, j.prompt), text);
        p.right(cols[1], num(p.a, @floatFromInt(j.gen), 0), text);
        const odd: ?[]const u8 = for ([_][2][]const u8{ .{ "error", tr("failed", "falló") }, .{ "cancelled", tr("cancelled", "cancelada") }, .{ "max_tokens", tr("cut off", "cortada") }, .{ "model_context_window_exceeded", tr("cut off", "cortada") } }) |x| {
            if (std.mem.eql(u8, j.finish, x[0])) break x[1];
        } else null;
        if (odd) |o| p.right(p.x1, o, if (std.mem.eql(u8, j.finish, "error")) warn else muted) else {
            p.right(cols[2], if (j.cycles > 0) num(p.a, perPass(j), 1) else "–", text);
            p.right(p.x1, if (j.gen > 1) num(p.a, speed(j), 0) else "–", text); // the first token takes no writing
        }
        p.y += row;
    }
}

/// Who asks: the task that Claude Code gave to the agent, cut to `w` pixels.
fn name(p: *Panel, j: data.Job, w: i32) []const u8 {
    if (j.agent.len == 0) return if (p.several) p.say("Main {s}", "Principal {s}", .{j.session[0..@min(4, j.session.len)]}) else tr("Main", "Principal");
    const s = p.names.map.get(j.agent) orelse data.Names.nameless(p.a, j.agent);
    if (p.f.body.width(s) <= w) return s;
    var end: usize = 0;
    var it = std.unicode.Utf8View.initUnchecked(s).iterator();
    while (it.nextCodepoint()) |_| {
        if (p.f.body.width(s[0..it.i]) + p.f.body.width("…") > w) break;
        end = it.i;
    }
    return p.fmt("{s}…", .{std.mem.trimEnd(u8, s[0..end], " ")});
}

/// Whether more than one Claude Code is in sight, so that each `Main` says which it is.
fn severalSessions(s: data.Stats) bool {
    var first: ?[]const u8 = null;
    for ([_][]const data.Job{ s.jobs, s.hist }) |list| for (list) |j| if (j.agent.len == 0) {
        if (!std.mem.eql(u8, first orelse j.session, j.session)) return true;
        first = j.session;
    };
    return false;
}

/// Tokens per second of a reply. The first token comes out of reading the prompt.
fn speed(j: data.Job) f64 {
    return div(@floatFromInt(j.gen -| 1), j.write_s);
}

fn div(a: f64, b: f64) f64 {
    return if (b > 0) a / b else 0;
}

fn gib(a: std.mem.Allocator, bytes: u64) []const u8 {
    return num(a, @as(f64, @floatFromInt(bytes)) / (1 << 30), 1);
}

/// 1234 -> "1234", 12345 -> "12,345", 3.14 -> "3.1", and the other way round in Spanish: groups from five digits up.
fn num(a: std.mem.Allocator, v: f64, decimals: u8) []const u8 {
    const p10 = std.math.pow(f64, 10, @floatFromInt(decimals));
    const all: u64 = @intFromFloat(@round(std.math.clamp(v, 0, 1e12) * p10));
    const whole = all / @as(u64, @intFromFloat(p10));
    var out: std.ArrayList(u8) = .empty;
    var buf: [24]u8 = undefined;
    const digits = std.fmt.bufPrint(&buf, "{d}", .{whole}) catch unreachable;
    for (digits, 0..) |ch, i| {
        if (i > 0 and digits.len > 4 and (digits.len - i) % 3 == 0) out.append(a, if (lang.spanish) '.' else ',') catch return "";
        out.append(a, ch) catch return "";
    }
    if (decimals > 0) out.appendSlice(a, std.fmt.bufPrint(&buf, "{c}{d}", .{ if (lang.spanish) @as(u8, ',') else '.', all % @as(u64, @intFromFloat(p10)) }) catch unreachable) catch return "";
    return out.items;
}

/// 84312 -> "84.3k".
fn short(a: std.mem.Allocator, v: u64) []const u8 {
    const x: f64 = @floatFromInt(v);
    if (v < 1000) return num(a, x, 0);
    return lang.fmt(a, "{s}{s}", "{s} {s}", if (v < 999_950) .{ num(a, x / 1e3, 1), "k" } else .{ num(a, x / 1e6, 1), "M" });
}

/// Seconds under a minute, minutes under an hour, then hours and minutes: it changes no more than it has to.
fn span(a: std.mem.Allocator, secs: f64) []const u8 {
    const s: u64 = @intFromFloat(std.math.clamp(secs, 0, 1e9));
    if (s < 60) return std.fmt.allocPrint(a, "{d} s", .{s}) catch "";
    if (s < 3600) return std.fmt.allocPrint(a, "{d} min", .{s / 60}) catch "";
    return std.fmt.allocPrint(a, "{d} h {d} min", .{ s / 3600, s % 3600 / 60 }) catch "";
}

test "numbers and times, as each language writes them" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    defer lang.spanish = false;
    const a = arena.allocator();
    for ([_]bool{ false, true }) |es| {
        lang.spanish = es;
        for ([_]struct { []const u8, []const u8, []const u8 }{
            .{ "1234", "1234", num(a, 1234, 0) },              .{ "12,345", "12.345", num(a, 12345.4, 0) },
            .{ "1,234,567", "1.234.567", num(a, 1234567, 0) }, .{ "5.0", "5,0", num(a, 4.96, 1) },
            .{ "0", "0", num(a, -3, 0) },                      .{ "999", "999", short(a, 999) },
            .{ "84.3k", "84,3 k", short(a, 84312) },           .{ "1.0M", "1,0 M", short(a, 999_960) },
            .{ "59 s", "59 s", span(a, 59.9) },                .{ "2 h 14 min", "2 h 14 min", span(a, 8075) },
            .{ "0 s", "0 s", span(a, -1) },                    .{ "3 min", "3 min", span(a, 200) },
        }) |x| try std.testing.expectEqualStrings(if (es) x[1] else x[0], x[2]);
    }
}

test "every state fits in its window; EDITH_MONITOR_DUMP=DIR keeps the pictures" {
    const gpa = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    defer lang.spanish = false;
    const a = arena.allocator();
    var f: Fonts = try .open(a);
    var names: data.Names = .{};
    for ([_][2][]const u8{ .{ "a474ddfb20d8ef123", "Rediseñar el menú principal" }, .{ "a26fcef7d050c838e", "Menu tests" }, .{ "b11f", "Agent b11f" }, .{ "c00f", "修复碰撞 🚀 and menu" } }) |x| try names.map.put(a, x[0], x[1]);
    var rate: data.Rate = .{};
    for (&rate.past, 0..) |*v, i| v.* = if (i < 14) 0 else 108 + 24 * @sin(@as(f32, @floatFromInt(i)) * 0.9);
    const main: data.Job = .{ .state = .writing, .prompt = 84312, .cached = 81200, .gen = 1204, .write_s = 11.3, .since = 989 };
    const agents = [_]data.Job{
        main,                                                                 .{ .agent = "a474ddfb20d8ef123", .state = .reading, .prompt = 126216, .cached = 9100, .read = 78300, .read_s = 40, .since = 960 },
        .{ .agent = "a26fcef7d050c838e", .state = .searching, .since = 997 }, .{ .agent = "b11f", .since = 988 },
        .{ .agent = "c00f", .since = 900 },                                   .{ .agent = "d00f", .since = 500 },
        .{ .agent = "e00f", .since = 300 },                                   .{ .agent = "f00f", .since = 100 },
    };
    const hist = [_]data.Job{ .{ .prompt = 21506, .gen = 812, .cycles = 162, .write_s = 6.4 }, .{ .agent = "a474ddfb20d8ef123", .prompt = 18400, .gen = 402, .write_s = 3.4, .finish = "cancelled" }, .{ .agent = "a26fcef7d050c838e", .prompt = 24711, .gen = 1530, .cycles = 319, .write_s = 11.7 }, .{ .prompt = 249315, .gen = 2048, .cycles = 402, .write_s = 19.8 } };
    const some: data.Stats = .{ .name = "Muse Glimmer 1.5 30B", .ctx = 262144, .started = -7075, .now = 1000, .requests = 1298, .jobs = agents[0..4], .total = .{ .prompt = 2_604_312, .cached = 2_130_000, .read = 2_604_312, .gen = 92_514, .read_s = 374, .write_s = 838, .cycles = 18_400, .drafted = 276_000, .accepted = 74_100 }, .cache = .{ .used_mib = 3174, .limit_mib = 8192 }, .hist = &hist };
    var many = some;
    many.jobs = &agents;
    many.errors = 2;
    var idle = some;
    idle.jobs = &.{};
    const machine_: data.Machine.Sample = .{ .gpu = .{ .busy = 97, .vram = 16_320_000_000, .vram_total = 17_095_983_104, .temp = 61, .power = 245 }, .cpu = 4, .mem = 13 << 30, .mem_total = 33_549_000_000 };
    var full = machine_;
    full.gpu.?.vram = 17_000_000_000;
    full.gpu.?.temp = 107;
    var stuck = some;
    stuck.now = 990;
    var failed = idle;
    failed.hist = &.{.{ .prompt = 21506, .finish = "error" }};
    var short_ = some;
    short_.jobs = agents[0..2];
    for ([_]struct { []const u8, ?data.Stats, data.Machine.Sample, i32, i32 }{
        .{ "busy", some, machine_, size[0], size[1] },     .{ "many", many, full, size[0], size[1] },
        .{ "two", short_, machine_, size[0], size[1] },    .{ "idle", idle, machine_, size[0], size[1] },
        .{ "failed", failed, machine_, size[0], size[1] }, .{ "off", null, machine_, size[0], size[1] },
        .{ "stuck", stuck, machine_, size[0], size[1] },   .{ "new", .{ .name = "Muse", .ctx = 262144, .now = 1000, .started = 998 }, .{}, size[0], size[1] },
        .{ "squeezed", many, full, size[0], 240 },         .{ "wide", some, machine_, 1000, 900 },
    }) |x| for ([_]bool{ false, true }) |es| for (std.enums.values(Page)) |page| {
        lang.spanish = es;
        const name_, const s, const m, const w, const h = x;
        const px = try a.alloc(u32, @intCast(w * h));
        render(a, .{ .px = px, .w = w, .h = h }, &f, .{ .page = page, .focus = true, .stats = s, .machine = m, .rate = &rate, .names = &names, .port = 8000, .now = 1000 });
        for (0..@intCast(h)) |j| for (0..3 * u - 2) |i| { // the margins stay clean
            const line_ = px[j * @as(usize, @intCast(w)) ..][0..@intCast(w)];
            try std.testing.expectEqual([2]u32{ bg, bg }, [2]u32{ line_[i], line_[line_.len - 1 - i] });
        };
        // in a window of a proper size, nothing reaches the tabs
        if (h >= size[1]) for (@intCast((h - band - 2) * w)..@intCast((h - band + 2) * w)) |k| try std.testing.expectEqual(bg, px[k]);
        const dir = c.getenv("EDITH_MONITOR_DUMP") orelse continue;
        const out = c.fopen((try std.fmt.allocPrintSentinel(a, "{s}/{s}-{s}-{s}.ppm", .{ std.mem.span(dir), tr("en", "es"), name_, @tagName(page) }, 0)).ptr, "w") orelse return error.CannotWrite;
        defer _ = c.fclose(out);
        _ = c.fprintf(out, "P6 %d %d 255\n", w, h);
        for (px) |v| for ([_]u5{ 16, 8, 0 }) |sh| {
            _ = c.fputc(@intCast(v >> sh & 255), out);
        };
    };
}

test "what needs a look: little video memory, a hot GPU" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var p: Panel = undefined;
    p.a = arena.allocator();
    for ([_]struct { u64, u64, bool, bool }{ .{ 255, 104, true, false }, .{ 256, 105, false, true }, .{ 0, 200, true, true } }) |x| {
        const m: data.Machine.Sample = .{ .gpu = .{ .busy = 1, .vram = (1000 - x[0]) << 20, .vram_total = 1000 << 20, .temp = x[1], .power = 0 } };
        try std.testing.expectEqual([2]bool{ x[2], x[3] }, [2]bool{ vram(m).trouble != null, gpu(&p, m).trouble != null });
    }
}

test "tabs: each word is its own, and the pages go round" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var f: Fonts = try .open(arena.allocator());
    defer lang.spanish = false;
    const y = size[1] - 3 * u;
    for ([_]bool{ false, true }) |es| {
        lang.spanish = es;
        var x: i32 = 3 * u;
        for (std.enums.values(Page)) |page| {
            const w = f.body.width(page.title());
            for ([_]i32{ x, x + w - 1 }) |at| try std.testing.expectEqual(page, tab(&f, size[1], at, y).?);
            x += w + 2 * u;
        }
        try std.testing.expectEqual(null, tab(&f, size[1], x + u, y));
    }
    try std.testing.expectEqual(null, tab(&f, size[1], 3 * u, size[1] - band - 1));
    try std.testing.expectEqual(Page.summary, Page.activity.turn(1));
    try std.testing.expectEqual(Page.activity, Page.summary.turn(-1));
}
