//! The part of Anthropic's API that Claude Code uses: a thread and a request per connection. The GPU thread (sched.zig)
//! writes the replies.
const std = @import("std");
const vk = @import("vk.zig");
const api = @import("api.zig");
const chat = @import("chat.zig");
const engine = @import("engine.zig");
const search = @import("search.zig");
const stats = @import("stats.zig");
const store = @import("store.zig");
const tk = @import("tokenizer.zig");
const Sched = @import("sched.zig").Sched;
const Job = @import("sched.zig").Job;
const cmds = @import("cmds.zig");
const c = vk.c;

const max_body = 64 << 20;
const ping_ms = 5000;
const stream_head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
const one: c_int = 1; // for setsockopt
const rdhup = 0x2000; // POLLRDHUP, which the headers keep behind _GNU_SOURCE

pub fn serve(x: cmds.Ctx) !bool {
    const ctx = try x.int("--ctx", 262144);
    if (ctx < 4096) return cmds.badOption("--ctx", "4096 tokens or more");
    const port = std.math.cast(u16, try x.int("--port", 8000)) orelse return cmds.badOption("--port", "a port");
    const fd = try bind(port); // before spending time on the model
    if (x.opt("--draft") == null and !x.has("--no-draft")) std.debug.print("without --draft it writes much more slowly\n", .{});
    const e = try x.load(.{ .ctx = ctx });
    var t = try tk.Tokenizer.init(x.gpa, &e.file);
    const d = try x.gpa.create(Sched);
    d.* = .{ .gpa = x.gpa, .io = x.io, .e = e, .s = try .init(x.gpa, e, @as(u64, try x.int("--cache-gib", 8)) << 30), .ctx = ctx, .efd = c.eventfd(0, 0) };
    const s = Server{ .gpa = x.gpa, .io = x.io, .t = &t, .d = d, .ctx = ctx, .search = x.opt("--search") };
    d.stats.open(port, ctx);
    (try std.Thread.spawn(.{}, Sched.run, .{d})).detach();
    try s.listen(fd);
    return true;
}

/// Only for this machine: there is no password.
fn bind(port: u16) !c_int {
    const fd = c.socket(c.AF_INET, c.SOCK_STREAM | c.SOCK_CLOEXEC, 0);
    if (fd < 0) return error.Socket;
    _ = c.setsockopt(fd, c.SOL_SOCKET, c.SO_REUSEADDR, &one, @sizeOf(c_int));
    var addr = std.mem.zeroes(c.struct_sockaddr_in);
    addr.sin_family = c.AF_INET;
    addr.sin_port = std.mem.nativeToBig(u16, port);
    addr.sin_addr.s_addr = std.mem.nativeToBig(u32, 0x7F000001);
    if (c.bind(fd, @ptrCast(&addr), @sizeOf(c.struct_sockaddr_in)) < 0) {
        std.debug.print("port {d} is taken\n", .{port});
        return error.CannotListen;
    }
    return fd;
}

const Server = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    t: *const tk.Tokenizer,
    d: *Sched,
    ctx: u32,
    search: ?[]const u8,

    fn listen(s: *const Server, fd: c_int) !void {
        if (c.listen(fd, 64) < 0) return error.CannotListen;
        std.debug.print("listening, {d} tokens of context\n", .{s.ctx});
        while (true) {
            const cfd = c.accept(fd, null, null);
            if (cfd < 0) continue;
            // a client that neither sends nor reads does not stay forever
            const tv: c.struct_timeval = .{ .tv_sec = 60, .tv_usec = 0 };
            _ = c.setsockopt(cfd, c.SOL_SOCKET, c.SO_RCVTIMEO, &tv, @sizeOf(c.struct_timeval));
            _ = c.setsockopt(cfd, c.SOL_SOCKET, c.SO_SNDTIMEO, &tv, @sizeOf(c.struct_timeval));
            _ = c.setsockopt(cfd, c.IPPROTO_TCP, c.TCP_NODELAY, &one, @sizeOf(c_int));
            const th = std.Thread.spawn(.{}, connection, .{ s, cfd }) catch {
                _ = c.close(cfd);
                continue;
            };
            th.detach();
        }
    }

    fn connection(s: *const Server, fd: c_int) void {
        defer _ = c.close(fd);
        s.handle(fd) catch |err| if (err != error.ClientClosed) std.debug.print("request: {s}\n", .{@errorName(err)});
    }

    fn handle(s: *const Server, fd: c_int) !void {
        var arena: std.heap.ArenaAllocator = .init(s.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var buf: std.ArrayList(u8) = .empty;
        const head = while (true) {
            if (std.mem.find(u8, buf.items, "\r\n\r\n")) |i| break i + 4;
            if (buf.items.len > 1 << 16) return fail(a, fd, 431, "invalid_request_error", "headers too large");
            try receive(a, fd, &buf);
        };
        var len: usize = 0;
        var who: [2]stats.Name = @splat(.{}); // the session, and the agent of it
        var lines = std.mem.splitSequence(u8, buf.items[0..head], "\r\n");
        _ = lines.first();
        while (lines.next()) |l| {
            const colon = std.mem.findScalar(u8, l, ':') orelse continue;
            const value = std.mem.trim(u8, l[colon + 1 ..], " \t");
            if (std.ascii.eqlIgnoreCase(l[0..colon], "content-length")) len = std.fmt.parseInt(usize, value, 10) catch return refuse(a, fd, 400, "invalid_request_error", "invalid Content-Length");
            for ([_][]const u8{ "x-claude-code-session-id", "x-claude-code-agent-id" }, &who) |h, *x| if (std.ascii.eqlIgnoreCase(l[0..colon], h)) {
                x.* = .of(value);
            };
            if (std.ascii.eqlIgnoreCase(l[0..colon], "transfer-encoding")) return refuse(a, fd, 411, "invalid_request_error", "send the body with Content-Length, not in chunks");
            // only a browser sends it: a web page cannot read the replies, but it could keep the GPU busy
            if (std.ascii.eqlIgnoreCase(l[0..colon], "origin")) return refuse(a, fd, 403, "permission_error", "requests from web pages are not accepted");
            if (std.ascii.eqlIgnoreCase(l[0..colon], "expect")) try send(fd, "HTTP/1.1 100 Continue\r\n\r\n");
        }
        if (len > max_body) return refuse(a, fd, 413, "request_too_large", "request body too large");
        try buf.ensureTotalCapacity(a, head + len);
        while (buf.items.len < head + len) try receive(a, fd, &buf);
        var words = std.mem.tokenizeAny(u8, buf.items[0..std.mem.find(u8, buf.items, "\r\n").?], " ?");
        const method = words.next() orelse "";
        const path = words.next() orelse "";
        const body = buf.items[head..][0..len];
        const post = std.mem.eql(u8, method, "POST");
        if (std.mem.eql(u8, method, "HEAD")) return respond(a, fd, 200, "");
        if (post and std.mem.eql(u8, path, "/v1/messages")) return s.messages(a, fd, body, false, who);
        if (post and std.mem.eql(u8, path, "/v1/messages/count_tokens")) return s.messages(a, fd, body, true, who);
        if (std.mem.eql(u8, path, "/v1/models")) return respond(a, fd, 200, try std.fmt.allocPrint(a,
            \\{{"data":[{{"type":"model","id":"muse","display_name":"Muse Glimmer 1.5 30B","created_at":"2026-01-01T00:00:00Z","max_input_tokens":{d}}}],"has_more":false,"first_id":"muse","last_id":"muse"}}
        , .{s.ctx}));
        return fail(a, fd, 404, "not_found_error", "unknown route");
    }

    fn messages(s: *const Server, a: std.mem.Allocator, fd: c_int, body: []const u8, count: bool, who: [2]stats.Name) !void {
        const j = try s.gpa.create(Job);
        j.* = .{ .gpa = s.gpa, .arena = .init(s.gpa), .req = undefined, .prng = undefined, .t0 = cmds.now(), .io = s.io, .efd = c.eventfd(0, c.EFD_CLOEXEC) };
        defer j.deinit();
        const ja = j.arena.allocator();
        j.req = api.Request.parse(ja, body) catch |err| return s.invalid(a, fd, err);
        const prompt = j.req.prompt(ja) catch |err| return s.invalid(a, fd, err);
        try j.seq.toks.append(s.gpa, tk.begin_of_text);
        s.t.encode(s.gpa, prompt, true, &j.seq.toks) catch |err| return s.invalid(a, fd, err);
        const n: u32 = @intCast(j.seq.toks.items.len);
        if (std.mem.findScalar(u32, j.seq.toks.items, tk.eot)) |i| j.seq.system = @intCast(i + 1);
        if (count) return respond(a, fd, 200, try std.fmt.allocPrint(a, "{{\"input_tokens\":{d}}}", .{n}));
        // in the API's words: Claude Code recognizes them and compacts the conversation
        if (n >= s.ctx) return fail(a, fd, 400, "invalid_request_error", try std.fmt.allocPrint(a, "prompt is too long: {d} tokens > {d} maximum", .{ n, s.ctx - 1 }));
        var ts: c.struct_timespec = undefined;
        _ = c.clock_gettime(c.CLOCK_REALTIME, &ts);
        j.prng = .init(j.req.seed orelse @as(u64, @intCast(ts.tv_nsec)) *% 0x9E3779B97F4A7C15 +% @as(u64, @intCast(ts.tv_sec)));
        // ids come from the clock even with a seed: Claude Code merges two turns that share one
        j.ids = .init(@as(u64, @intCast(ts.tv_nsec)) *% 0xD1342543DE82EF95 +% @as(u64, @intCast(ts.tv_sec)) +% @intFromPtr(j));
        j.reply = .{ .a = ja, .t = s.t, .r = &j.req, .out = &j.pending, .out_gpa = s.gpa, .rng = j.ids.random(), .usage = .{ .prompt = n } };
        j.line.session, j.line.agent = who;
        s.d.submit(j) catch |err| return if (err == error.Overloaded) fail(a, fd, 529, "overloaded_error", "Overloaded") else err;
        s.relay(a, fd, j) catch |err| {
            // the client left: the GPU thread lets go of the job first
            j.cancel.store(true, .monotonic);
            while (!done(j)) {
                s.d.wake();
                var p = [_]c.struct_pollfd{.{ .fd = j.efd, .events = c.POLLIN, .revents = 0 }};
                _ = c.poll(&p, 1, 1000);
                drain(j.efd);
            }
            return err;
        };
    }

    /// Sends what the job writes until it is done.
    fn relay(s: *const Server, a: std.mem.Allocator, fd: c_int, j: *Job) !void {
        var bytes: std.ArrayList(u8) = .empty;
        defer bytes.deinit(s.gpa);
        var started = false;
        var last = cmds.now();
        while (true) {
            var p = [_]c.struct_pollfd{ .{ .fd = j.efd, .events = c.POLLIN, .revents = 0 }, .{ .fd = fd, .events = c.POLLIN | rdhup, .revents = 0 } };
            const n = c.poll(&p, 2, ping_ms);
            if (p[1].revents != 0) return error.ClientClosed; // it has nothing more to say: it left
            if (j.req.stream and cmds.now() - last > ping_ms / 1000) { // also while it waits for its turn
                if (!started) try send(fd, stream_head);
                started = true;
                try send(fd, "event: ping\ndata: {\"type\":\"ping\"}\n\n");
                last = cmds.now();
            }
            if (n == 0) continue;
            drain(j.efd);
            j.mu.lockUncancelable(j.io);
            std.mem.swap(std.ArrayList(u8), &bytes, &j.out);
            const state = j.state;
            const failed = if (state == .done) j.failed else null; // until then, the GPU thread still has the job
            j.mu.unlock(j.io);
            if (failed) |err| {
                std.debug.print("request failed: {s}\n", .{@errorName(err)});
                if (err == error.NothingAllowed and !started) return fail(a, fd, 400, "invalid_request_error", "output_config: no text meets the schema");
                const e = "{\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"internal error\"}}";
                return if (started) send(fd, "event: error\ndata: " ++ e ++ "\n\n") else respond(a, fd, 500, e);
            }
            if (j.req.stream) {
                if (!started and bytes.items.len > 0) {
                    try send(fd, stream_head);
                    started = true;
                }
                if (bytes.items.len > 0) last = cmds.now();
                try send(fd, bytes.items);
                bytes.clearRetainingCapacity();
            } else if (state == .done) return respond(a, fd, 200, bytes.items);
            if (state == .done) return;
            if (state == .searching) try s.runSearch(j);
        }
    }

    fn runSearch(s: *const Server, j: *Job) !void {
        const a = j.arena.allocator();
        const max = if (chat.get(j.req.web_search.?, "max_uses")) |m| std.fmt.parseInt(u32, if (m == .number_string) m.number_string else "8", 10) catch 8 else 8;
        var results: []const search.Result = &.{};
        var err: ?[]const u8 = null;
        if (j.reply.usage.searches >= max) {
            err = "max_uses_exceeded";
        } else if (j.query.len == 0) {
            err = "invalid_tool_input";
        } else if (s.search) |u| {
            results = search.search(a, u, j.query, 10, j.req.web_search.?) catch |e| blk: {
                std.debug.print("web search: {s}\n", .{@errorName(e)});
                err = if (e == error.SearchLimited) "too_many_requests" else "unavailable";
                break :blk &.{};
            };
        } else err = "unavailable";
        const text = try j.reply.searched(j.query, results, err);
        const before = j.seq.toks.items.len;
        try s.t.encode(s.gpa, text, true, &j.seq.toks);
        j.reply.usage.prompt += @intCast(j.seq.toks.items.len - before);
        j.sampled = false;
        j.mu.lockUncancelable(j.io);
        j.state = .ready;
        j.mu.unlock(j.io);
        s.d.wake();
    }

    fn invalid(_: *const Server, a: std.mem.Allocator, fd: c_int, err: anyerror) !void {
        if (err == error.OutOfMemory) return err;
        const why = switch (err) {
            error.InvalidJson => "the body is not a JSON object",
            error.NoTools => "tool_choice: there are no tools",
            error.ImpossibleSchema => "output_config: no text meets the schema",
            error.UnknownTool => "tool_choice: that tool is not in tools",
            error.MissingMessages => "messages: field required",
            error.MissingContent => "messages: every message needs a role and a content",
            error.InvalidTool => "tools: every tool needs a name",
            error.InvalidNumber => "a numeric field has an invalid value",
            error.InvalidUtf8 => "the text is not valid UTF-8",
            else => "messages: unexpected structure",
        };
        return fail(a, fd, 400, "invalid_request_error", why);
    }
};

fn done(j: *Job) bool {
    j.mu.lockUncancelable(j.io);
    defer j.mu.unlock(j.io);
    if (j.state == .searching) j.state = .ready; // nobody is going to search: back to the GPU thread, to be dropped
    return j.state == .done;
}

fn drain(efd: c_int) void {
    var p = [_]c.struct_pollfd{.{ .fd = efd, .events = c.POLLIN, .revents = 0 }};
    var n: u64 = 0;
    if (c.poll(&p, 1, 0) > 0) _ = c.read(efd, &n, 8);
}

/// An error for a request whose body has not been read: closing with something unread would drop the reply on its way.
fn refuse(a: std.mem.Allocator, fd: c_int, code: u32, kind: []const u8, why: []const u8) !void {
    try fail(a, fd, code, kind, why);
    _ = c.shutdown(fd, c.SHUT_WR);
    var rest: [1 << 16]u8 = undefined;
    const t0 = cmds.now();
    while (cmds.now() - t0 < 10 and c.recv(fd, &rest, rest.len, 0) > 0) {}
}

fn receive(a: std.mem.Allocator, fd: c_int, buf: *std.ArrayList(u8)) !void {
    try buf.ensureUnusedCapacity(a, 1 << 16);
    const room = buf.unusedCapacitySlice();
    const n = c.recv(fd, room.ptr, room.len, 0);
    if (n <= 0) return error.ClientClosed;
    buf.items.len += @intCast(n);
}

fn send(fd: c_int, bytes: []const u8) !void {
    var at: usize = 0;
    while (at < bytes.len) {
        const n = c.send(fd, bytes[at..].ptr, bytes.len - at, c.MSG_NOSIGNAL);
        if (n <= 0) return error.ClientClosed;
        at += @intCast(n);
    }
}

fn respond(a: std.mem.Allocator, fd: c_int, status: u32, body: []const u8) !void {
    const name = switch (status) {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        411 => "Length Required",
        413 => "Content Too Large",
        431 => "Request Header Fields Too Large",
        529 => "Overloaded",
        else => "Internal Server Error",
    };
    try send(fd, try std.fmt.allocPrint(a, "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}", .{ status, name, body.len, body }));
}

fn fail(a: std.mem.Allocator, fd: c_int, status: u32, ty: []const u8, message: []const u8) !void {
    var w: std.Io.Writer.Allocating = .init(a);
    try w.writer.print("{{\"type\":\"error\",\"error\":{{\"type\":\"{s}\",\"message\":", .{ty});
    try chat.jsonString(&w.writer, message);
    try w.writer.writeAll("}}");
    return respond(a, fd, status, w.written());
}
