//! Anthropic's server tool `web_search_*`, run against a SearXNG-compatible JSON API. Plain HTTP only: it is expected on
//! this machine.
const std = @import("std");
const chat = @import("chat.zig");
const cmds = @import("cmds.zig");
const c = @import("vk.zig").c;

pub const Result = struct { title: []const u8, url: []const u8, snippet: []const u8, age: ?[]const u8 = null };

const max_response = 8 << 20;
const timeout_s = 30; // for connect, send, each read and all of them: a backend that hangs must not hang the request
const max_snippet = 1000; // bytes: some engines return whole pages

/// Up to `n` results for `query` from `base` ("http://host[:port][/prefix]"); memory from `a` (an arena).
/// `tool`: the request's definition of the search, with the domains it allows or blocks.
pub fn search(a: std.mem.Allocator, base: []const u8, query: []const u8, n: usize, tool: std.json.Value) ![]Result {
    const u = try parseUrl(base);
    var path: std.Io.Writer.Allocating = .init(a);
    try path.writer.print("{s}/search?format=json&q=", .{u.prefix});
    try percent(&path.writer, try within(a, query, chat.items(chat.get(tool, "allowed_domains"))));
    return parseResults(a, try get(a, u.host, u.port, path.written()), n, tool);
}

const Url = struct { host: []const u8, port: []const u8, prefix: []const u8 };

fn parseUrl(base: []const u8) !Url {
    const rest = if (std.mem.startsWith(u8, base, "http://")) base[7..] else return error.SearchUrlNotHttp;
    const slash = std.mem.indexOfScalar(u8, rest, '/') orelse rest.len;
    const hp = rest[0..slash];
    const colon = std.mem.lastIndexOfScalar(u8, hp, ':');
    return .{
        .host = if (colon) |k| hp[0..k] else hp,
        .port = if (colon) |k| hp[k + 1 ..] else "80",
        .prefix = std.mem.trimEnd(u8, rest[slash..], "/"),
    };
}

/// RFC 3986: unreserved characters as they are, every other byte as %XX.
fn percent(w: *std.Io.Writer, s: []const u8) !void {
    for (s) |ch| {
        if (std.ascii.isAlphanumeric(ch) or ch == '-' or ch == '.' or ch == '_' or ch == '~') try w.writeByte(ch) else try w.print("%{X:0>2}", .{ch});
    }
}

fn get(a: std.mem.Allocator, host: []const u8, port: []const u8, path: []const u8) ![]const u8 {
    const hz = try a.dupeSentinel(u8, host, 0);
    const pz = try a.dupeSentinel(u8, port, 0);
    var hints = std.mem.zeroes(c.struct_addrinfo);
    hints.ai_family = c.AF_UNSPEC;
    hints.ai_socktype = c.SOCK_STREAM;
    var res: ?*c.struct_addrinfo = null;
    if (c.getaddrinfo(hz.ptr, pz.ptr, &hints, &res) != 0) return error.SearchHostUnknown;
    defer c.freeaddrinfo(res);
    const fd = try connect(res);
    defer _ = c.close(fd);
    const req = try std.fmt.allocPrint(a, "GET {s} HTTP/1.0\r\nHost: {s}:{s}\r\nAccept: application/json\r\nConnection: close\r\n\r\n", .{ path, host, port });
    var off: usize = 0;
    while (off < req.len) {
        const n = c.send(fd, req.ptr + off, req.len - off, c.MSG_NOSIGNAL);
        if (n <= 0) return error.SearchUnreachable;
        off += @intCast(n);
    }
    var buf: std.ArrayList(u8) = .empty;
    var chunk: [1 << 16]u8 = undefined;
    const t0 = cmds.now();
    while (true) {
        if (cmds.now() - t0 > timeout_s) return error.SearchTimeout; // one that sends a byte now and then
        const n = c.recv(fd, &chunk, chunk.len, 0);
        if (n < 0) return error.SearchTimeout;
        if (n == 0) break;
        try buf.appendSlice(a, chunk[0..@intCast(n)]);
        if (buf.items.len > max_response) return error.SearchResponseTooLarge;
    }
    return httpBody(buf.items);
}

/// To the first of the addresses that answers: "localhost" is ::1 as well as 127.0.0.1.
fn connect(addresses: ?*c.struct_addrinfo) !c_int {
    var at = addresses;
    while (at) |ai| : (at = ai.ai_next) {
        const fd = c.socket(ai.ai_family, ai.ai_socktype, ai.ai_protocol);
        if (fd < 0) continue;
        const tv: c.struct_timeval = .{ .tv_sec = timeout_s, .tv_usec = 0 };
        _ = c.setsockopt(fd, c.SOL_SOCKET, c.SO_RCVTIMEO, &tv, @sizeOf(c.struct_timeval));
        _ = c.setsockopt(fd, c.SOL_SOCKET, c.SO_SNDTIMEO, &tv, @sizeOf(c.struct_timeval));
        if (c.connect(fd, ai.ai_addr, ai.ai_addrlen) == 0) return fd;
        _ = c.close(fd);
    }
    return error.SearchUnreachable;
}

/// The body of a complete response with status 200. The request says HTTP/1.0, so it never comes in chunks.
fn httpBody(resp: []const u8) ![]const u8 {
    const end = std.mem.indexOf(u8, resp, "\r\n\r\n") orelse return error.SearchBadResponse;
    if (!std.mem.startsWith(u8, resp, "HTTP/1.") or resp.len < 12 or !std.mem.eql(u8, resp[9..12], "200")) return error.SearchHttpError;
    return resp[end + 4 ..];
}

/// The query for the search engines: told the domains, they fill the results with them. Not all of them listen.
fn within(a: std.mem.Allocator, query: []const u8, domains: []const std.json.Value) ![]const u8 {
    var w: std.Io.Writer.Allocating = .init(a);
    try w.writer.writeAll(query);
    var n: usize = 0;
    for (domains) |d| if (d == .string and d.string.len > 0) {
        try w.writer.print("{s}site:{s}", .{ if (n == 0) " (" else " OR ", d.string });
        n += 1;
    };
    if (n > 0) try w.writer.writeByte(')');
    return w.written();
}

/// Whether `url` is in one of the domains of `list` ("example.com" or "example.com/blog"), or in a subdomain.
fn inDomains(url: []const u8, list: []const std.json.Value) bool {
    const start = if (std.mem.find(u8, url, "://")) |i| i + 3 else 0;
    for (list) |d| if (d == .string and d.string.len > 0) {
        const host = d.string[0 .. std.mem.findScalar(u8, d.string, '/') orelse d.string.len];
        const end = std.mem.findAnyPos(u8, url, start, "/?#:") orelse url.len;
        const own = url[start..end];
        const sub = own.len > host.len and own[own.len - host.len - 1] == '.';
        if ((own.len == host.len or sub) and std.ascii.endsWithIgnoreCase(own, host) and std.mem.startsWith(u8, url[end..], d.string[host.len..])) return true;
    };
    return false;
}

fn parseResults(a: std.mem.Allocator, json: []const u8, n: usize, tool: std.json.Value) ![]Result {
    const allowed = chat.items(chat.get(tool, "allowed_domains"));
    const blocked = chat.items(chat.get(tool, "blocked_domains"));
    const root = std.json.parseFromSliceLeaky(std.json.Value, a, json, .{}) catch return error.SearchBadResponse;
    const list = if (root == .object) root.object.get("results") orelse return error.SearchBadResponse else return error.SearchBadResponse;
    if (list != .array) return error.SearchBadResponse;
    var out: std.ArrayList(Result) = .empty;
    for (list.array.items) |r| {
        if (out.items.len == n) break;
        const url = strField(r, "url") orelse continue;
        if ((allowed.len > 0 and !inDomains(url, allowed)) or inDomains(url, blocked)) continue;
        try out.append(a, .{ .title = strField(r, "title") orelse url, .url = url, .snippet = cut(strField(r, "content") orelse ""), .age = strField(r, "publishedDate") });
    }
    if (list.array.items.len == 0) if (root.object.get("unresponsive_engines")) |u| if (u == .array and u.array.items.len > 0) return error.SearchLimited; // not the same as finding nothing
    return out.items;
}

fn cut(s: []const u8) []const u8 {
    if (s.len <= max_snippet) return s;
    var n: usize = max_snippet;
    while (n > 0 and s[n] & 0xC0 == 0x80) n -= 1; // not in the middle of a character
    return s[0..n];
}

fn strField(v: std.json.Value, key: []const u8) ?[]const u8 {
    const x = (if (v == .object) v.object.get(key) else null) orelse return null;
    return if (x == .string) x.string else null;
}

/// What the model reads back as the tool's result.
pub fn format(w: *std.Io.Writer, results: []const Result) !void {
    if (results.len == 0) return w.writeAll("No results.");
    for (results, 1..) |r, i| {
        if (i > 1) try w.writeAll("\n\n");
        try w.print("{d}. {s}\n{s}", .{ i, std.mem.trim(u8, r.title, " \n"), r.url });
        // snippets come with the page's line breaks and runs of spaces
        var words = std.mem.tokenizeAny(u8, r.snippet, " \t\r\n");
        var first = true;
        while (words.next()) |x| {
            try w.writeAll(if (first) "\n" else " ");
            try w.writeAll(x);
            first = false;
        }
    }
}

test "search: url, percent-encoding, body and results" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const u = try parseUrl("http://127.0.0.1:8888/searx/");
    try std.testing.expectEqualStrings("127.0.0.1", u.host);
    try std.testing.expectEqualStrings("8888", u.port);
    try std.testing.expectEqualStrings("/searx", u.prefix);
    try std.testing.expectEqualStrings("80", (try parseUrl("http://localhost")).port);
    try std.testing.expectError(error.SearchUrlNotHttp, parseUrl("https://x"));

    var w: std.Io.Writer.Allocating = .init(a);
    try percent(&w.writer, "godot 4 & jolt/ñ");
    try std.testing.expectEqualStrings("godot%204%20%26%20jolt%2F%C3%B1", w.written());

    const json = "{\"results\":[{\"title\":\"A\",\"url\":\"https://a\",\"content\":\"one\\n  two\"},{\"url\":\"https://b\"},{\"title\":\"no url\"},{\"title\":\"C\",\"url\":\"https://c\",\"publishedDate\":\"2026-12-01\"}]}";
    const resp = "HTTP/1.1 200 OK\r\n\r\n" ++ json;
    const rs = try parseResults(a, try httpBody(resp), 3, .null);
    try std.testing.expectEqual(@as(usize, 3), rs.len);
    try std.testing.expectEqualStrings("https://b", rs[1].title); // no title: the URL stands in
    try std.testing.expectEqualStrings("2026-12-01", rs[2].age.?);
    try std.testing.expectError(error.SearchHttpError, httpBody("HTTP/1.1 503 Busy\r\n\r\n"));

    try std.testing.expectEqual(0, (try parseResults(a, "{\"results\":[],\"unresponsive_engines\":[]}", 3, .null)).len);
    try std.testing.expectError(error.SearchLimited, parseResults(a, "{\"results\":[],\"unresponsive_engines\":[[\"google\",\"too many requests\"]]}", 3, .null));
    const long: [max_snippet + 1]u8 = ("x" ++ @as([max_snippet]u8, @bitCast(@as([max_snippet / 2][2]u8, @splat("ñ".*))))).*;
    try std.testing.expectEqual(max_snippet - 1, cut(&long).len);

    var f: std.Io.Writer.Allocating = .init(a);
    try format(&f.writer, rs[0..1]);
    try std.testing.expectEqualStrings("1. A\nhttps://a\none two", f.written());
}

test "search: a live backend, when EDITH_SEARCH_TEST_URL names one" {
    const url = std.c.getenv("EDITH_SEARCH_TEST_URL") orelse return error.SkipZigTest;
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const rs = try search(arena.allocator(), std.mem.span(url), "Godot Engine documentation", 5, .null);
    try std.testing.expect(rs.len > 0 and rs.len <= 5);
    try std.testing.expect(std.mem.startsWith(u8, rs[0].url, "http"));
}

test "searching in the allowed domains only" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tool = try std.json.parseFromSliceLeaky(std.json.Value, a, "{\"allowed_domains\":[\"b.org\"]}", .{});
    try std.testing.expectEqualStrings("jolt (site:b.org)", try within(a, "jolt", chat.items(chat.get(tool, "allowed_domains"))));
    try std.testing.expectEqualStrings("jolt (site:b.org OR site:c.org/x)", try within(a, "jolt", &.{ .{ .string = "b.org" }, .{ .string = "c.org/x" } }));
    try std.testing.expectEqualStrings("jolt", try within(a, "jolt", &.{}));
    try std.testing.expectEqual(0, (try parseResults(a, "{\"results\":[{\"url\":\"https://a.org\"}],\"unresponsive_engines\":[[\"google\",\"timeout\"]]}", 3, tool)).len);
}

test inDomains {
    const l = [_]std.json.Value{ .{ .string = "example.com" }, .{ .string = "b.org/blog" } };
    for ([_][]const u8{ "https://example.com", "https://docs.Example.com:8080/x", "http://b.org/blog/1" }) |u| try std.testing.expect(inDomains(u, &l));
    for ([_][]const u8{ "https://notexample.com/", "https://example.com.evil.net/", "https://b.org/", "https://x.net/?u=example.com" }) |u| try std.testing.expect(!inDomains(u, &l));
}
