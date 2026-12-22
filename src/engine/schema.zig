//! Whether a text is the start of a JSON value that follows a schema, so that the tokens that would break it are dropped.
//! Lengths, ranges, patterns and an allOf with several parts are not enforced.
const std = @import("std");
const Value = std.json.Value;

/// bad: no continuation can fix it; partial: it can continue; done: a whole value (a number could still go on).
pub const State = enum { bad, partial, done };

pub fn check(schema: Value, text: []const u8) State {
    return look(schema, text)[0];
}

/// Also whether the text ends inside a string that can go on with any characters.
pub fn look(schema: Value, text: []const u8) struct { State, bool } {
    var p: Parser = .{ .t = text, .root = schema };
    defer p.seen.deinit(gpa);
    p.space() catch |e| return .{ state(e), false };
    p.value(schema, 0) catch |e| return .{ state(e), p.open };
    return .{ if (p.i == text.len) .done else .bad, false };
}

fn state(e: Error) State {
    return if (e == error.End) .partial else .bad;
}

const Error = error{ Bad, End }; // End: the text ran out, and it was fine so far
const gpa = std.heap.c_allocator;

const Parser = struct {
    t: []const u8,
    i: usize = 0,
    root: Value,
    /// What each part of the schema gave at each place: alternatives that share parts would double the work at every level.
    seen: std.AutoHashMapUnmanaged(struct { part: usize, at: usize }, Error!usize) = .empty,
    choices: u32 = 0, // alternatives it is in
    open: bool = false, // the text ran out inside a string without restrictions

    const max_depth = 64;
    const max_space = 64; // of each run of blanks: a model that only writes blanks has to move on

    fn peek(p: *const Parser) Error!u8 {
        return if (p.i < p.t.len) p.t[p.i] else error.End;
    }

    fn expect(p: *Parser, lit: []const u8) Error!void {
        const rest = p.t[p.i..];
        const n = @min(rest.len, lit.len);
        if (!std.mem.eql(u8, rest[0..n], lit[0..n])) return error.Bad;
        if (n < lit.len) return error.End;
        p.i += n;
    }

    /// Skips blanks. At the end of the text this is no error: whoever needs another byte asks for it.
    fn space(p: *Parser) Error!void {
        const a = p.i;
        while (p.i < p.t.len and std.mem.indexOfScalar(u8, " \n\r\t", p.t[p.i]) != null) p.i += 1;
        if (p.i - a > max_space) return error.Bad;
    }

    fn value(p: *Parser, schema: Value, depth: u32) Error!void {
        if (p.choices == 0 or schema != .object or schema.object.count() == 0) return p.fresh(schema, depth);
        const k: @FieldType(@TypeOf(p.seen).KV, "key") = .{ .part = @intFromPtr(schema.object.keys().ptr), .at = p.i };
        const g = p.seen.getOrPut(gpa, k) catch return error.Bad;
        if (g.found_existing) {
            p.i = try g.value_ptr.*;
            return;
        }
        g.value_ptr.* = error.Bad; // while it is being tried: a part that needs itself without going on adds nothing
        const r: Error!usize = if (p.fresh(schema, depth)) |_| p.i else |e| e;
        p.seen.getPtr(k).?.* = r;
        _ = try r;
    }

    fn fresh(p: *Parser, schema: Value, depth: u32) Error!void {
        if (depth > max_depth) return error.Bad;
        if (key(schema, "$ref")) |r| if (r == .string) return p.value(resolve(p.root, r.string) orelse .null, depth + 1);
        if (key(schema, "const")) |v| return p.literal(v, depth);
        if (key(schema, "enum")) |v| if (v == .array) return p.any(v.array.items, depth, literal);
        for ([_][]const u8{ "anyOf", "oneOf" }) |k| if (key(schema, k)) |v| if (v == .array) return p.any(v.array.items, depth + 1, value);
        if (key(schema, "allOf")) |v| if (v == .array and v.array.items.len == 1) return p.value(v.array.items[0], depth + 1);
        switch (try p.peek()) {
            '{' => if (allows(schema, "object")) return p.object(schema, depth),
            '[' => if (allows(schema, "array")) return p.array(schema, depth),
            '"' => if (allows(schema, "string")) {
                _ = try p.string(null);
                return;
            },
            '-', '0'...'9' => {
                const real = allows(schema, "number");
                if (real or allows(schema, "integer")) return p.number(real);
            },
            't' => if (allows(schema, "boolean")) return p.expect("true"),
            'f' => if (allows(schema, "boolean")) return p.expect("false"),
            'n' => if (allows(schema, "null")) return p.expect("null"),
            else => {},
        }
        return error.Bad;
    }

    /// One of several alternatives: the one that reaches furthest.
    fn any(p: *Parser, alts: []const Value, depth: u32, f: fn (*Parser, Value, u32) Error!void) Error!void {
        p.choices += 1;
        defer p.choices -= 1;
        const a = p.i;
        var best: ?usize = null;
        var partial = false;
        for (alts) |v| {
            p.i = a;
            if (f(p, v, depth)) |_| best = @max(best orelse 0, p.i) else |e| partial = partial or e == error.End;
        }
        // one that can still go on wins: "1" with the alternatives 1 and 12
        if (partial) return error.End;
        p.i = best orelse return error.Bad;
    }

    fn literal(p: *Parser, v: Value, depth: u32) Error!void {
        switch (v) {
            .null => try p.expect("null"),
            .bool => |b| try p.expect(if (b) "true" else "false"),
            .number_string => |s| try p.expect(s),
            .string => |s| {
                // with characters that need escapes, any string goes
                for (s) |c| if (c < 0x20 or c == '"' or c == '\\') {
                    _ = try p.string(null);
                    return;
                };
                try p.expect("\"");
                try p.expect(s);
                try p.expect("\"");
            },
            else => try p.value(.null, depth + 1),
        }
    }

    /// Returns what is between the quotes, as written. With `names`, only a key that is left in it, without escapes.
    fn string(p: *Parser, names: ?Names) Error![]const u8 {
        try p.expect("\"");
        const a = p.i;
        while (true) {
            const c = p.peek() catch |e| {
                if (names) |n| {
                    if (!n.starts(p.t[a..])) return error.Bad;
                } else p.open = true;
                return e;
            };
            switch (c) {
                0...0x1f => return error.Bad,
                '"' => {
                    p.i += 1;
                    return p.t[a .. p.i - 1];
                },
                '\\' => {
                    if (names != null) return error.Bad;
                    p.i += 1;
                    const e = try p.peek();
                    p.i += 1;
                    if (e == 'u') {
                        for (0..4) |_| {
                            if (!std.ascii.isHex(try p.peek())) return error.Bad;
                            p.i += 1;
                        }
                    } else if (std.mem.indexOfScalar(u8, "\"\\/bfnrt", e) == null) return error.Bad;
                },
                0x20...0x21, 0x23...0x5b, 0x5d...0x7f => p.i += 1,
                else => { // UTF-8 in several bytes, maybe split between two tokens
                    const n = std.unicode.utf8ByteSequenceLength(c) catch return error.Bad;
                    for (1..n) |k| {
                        if (p.i + k >= p.t.len) return if (names != null and !names.?.starts(p.t[a..])) error.Bad else error.End;
                        const x = p.t[p.i + k];
                        // the second byte has a narrower range after these: overlong forms, surrogates, past U+10FFFF
                        const lo: u8 = if (k == 1 and c == 0xe0) 0xa0 else if (k == 1 and c == 0xf0) 0x90 else 0x80;
                        const hi: u8 = if (k == 1 and c == 0xed) 0x9f else if (k == 1 and c == 0xf4) 0x8f else 0xbf;
                        if (x < lo or x > hi) return error.Bad;
                    }
                    p.i += n;
                },
            }
        }
    }

    fn number(p: *Parser, real: bool) Error!void {
        if (try p.peek() == '-') p.i += 1;
        if (try p.peek() == '0') p.i += 1 else try p.digits();
        if (!real) return;
        if (p.i < p.t.len and p.t[p.i] == '.') {
            p.i += 1;
            try p.digits();
        }
        if (p.i < p.t.len and (p.t[p.i] | 0x20) == 'e') {
            p.i += 1;
            const c = try p.peek();
            if (c == '+' or c == '-') p.i += 1;
            try p.digits();
        }
    }

    fn digits(p: *Parser) Error!void {
        if (!std.ascii.isDigit(try p.peek())) return error.Bad;
        while (p.i < p.t.len and std.ascii.isDigit(p.t[p.i])) p.i += 1;
    }

    fn array(p: *Parser, schema: Value, depth: u32) Error!void {
        const items = key(schema, "items") orelse .null;
        const lo = int(key(schema, "minItems")) orelse 0;
        const hi = int(key(schema, "maxItems")) orelse std.math.maxInt(u32);
        try p.expect("[");
        try p.space();
        if (lo == 0 and try p.peek() == ']') {
            p.i += 1;
            return;
        }
        var n: u32 = 0;
        while (true) {
            if (n >= hi) return error.Bad;
            try p.value(items, depth + 1);
            n += 1;
            try p.space();
            const c = try p.peek();
            p.i += 1;
            if (c == ']' and n >= lo) return;
            if (c != ',' or n >= hi) return error.Bad;
            try p.space();
            _ = try p.peek();
        }
    }

    fn object(p: *Parser, schema: Value, depth: u32) Error!void {
        const props = key(schema, "properties");
        const extra = key(schema, "additionalProperties");
        // without additionalProperties other keys are valid too, but nobody asked for them
        const closed = props != null and props.? == .object and (extra == null or (extra.? == .bool and !extra.?.bool));
        var names: Names = .{ .props = if (closed) props.?.object.keys() else &.{} };
        const required: []const Value = if (key(schema, "required")) |r| (if (r == .array) r.array.items else &.{}) else &.{};
        var missing = required.len;
        try p.expect("{");
        try p.space();
        if (missing == 0 and try p.peek() == '}') {
            p.i += 1;
            return;
        }
        while (true) {
            const k = try p.string(if (closed) names else null);
            if (closed and !names.take(k)) return error.Bad;
            for (required) |r| if (r == .string and std.mem.eql(u8, r.string, k)) {
                missing -|= 1;
            };
            try p.space();
            try p.expect(":");
            try p.space();
            const sub = if (props) |x| key(x, k) else null;
            try p.value(sub orelse (if (extra) |x| (if (x == .object) x else .null) else .null), depth + 1);
            try p.space();
            const c = try p.peek();
            p.i += 1;
            if (c == '}' and missing == 0) return;
            if (c != ',' or (closed and !names.left())) return error.Bad;
            try p.space();
            _ = try p.peek();
        }
    }
};

/// The keys an object admits, and which ones it already has (the first 128 are tracked).
const Names = struct {
    props: []const []const u8,
    used: u128 = 0,

    fn free(n: Names, i: usize) bool {
        return i >= 128 or n.used >> @intCast(i) & 1 == 0;
    }
    fn starts(n: Names, s: []const u8) bool {
        for (n.props, 0..) |x, i| if (n.free(i) and std.mem.startsWith(u8, x, s)) return true;
        return false;
    }
    fn left(n: Names) bool {
        return n.starts("");
    }
    fn take(n: *Names, s: []const u8) bool {
        for (n.props, 0..) |x, i| if (n.free(i) and std.mem.eql(u8, x, s)) {
            if (i < 128) n.used |= @as(u128, 1) << @intCast(i);
            return true;
        };
        return false;
    }
};

fn key(v: Value, k: []const u8) ?Value {
    return if (v == .object) v.object.get(k) else null;
}

fn int(v: ?Value) ?u32 {
    const x = v orelse return null;
    return if (x == .number_string) std.fmt.parseInt(u32, x.number_string, 10) catch null else null;
}

/// Whether `type` admits `name`; without it, what properties or items imply, or anything.
fn allows(schema: Value, name: []const u8) bool {
    const t = key(schema, "type") orelse {
        if (key(schema, "properties") != null) return std.mem.eql(u8, name, "object");
        if (key(schema, "items") != null) return std.mem.eql(u8, name, "array");
        return true;
    };
    switch (t) {
        .string => |s| return std.mem.eql(u8, s, name),
        .array => |l| for (l.items) |x| {
            if (x == .string and std.mem.eql(u8, x.string, name)) return true;
        },
        else => {},
    }
    return false;
}

/// "#/$defs/Name" and the like, inside the schema itself.
pub fn resolve(root: Value, ref: []const u8) ?Value {
    if (!std.mem.startsWith(u8, ref, "#")) return null;
    var v = root;
    var it = std.mem.tokenizeScalar(u8, ref[1..], '/');
    while (it.next()) |k| v = key(v, k) orelse return null;
    return v;
}

test "a text is judged as the start of a value of the schema" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const Case = struct { []const u8, State };
    const cases = [_]struct { []const u8, []const Case }{
        .{
            \\{"type":"object","properties":{"title":{"type":"string"}},"required":["title"],"additionalProperties":false}
            ,
            &.{
                .{ "", .partial },                    .{ "Ordenar", .bad },
                .{ "```json", .bad },                 .{ "{", .partial },
                .{ "{}", .bad },                      .{ "{\"ti", .partial },
                .{ "{\"tx", .bad },                   .{ "{\"title\"", .partial },
                .{ "{\"title\": 3", .bad },           .{ "{\"title\": \"a \\\"b", .partial },
                .{ "{\"title\": \"a\nb", .bad },      .{ "{\"title\": \"a\",", .bad },
                .{ "{\"title\": \"ñ\"}", .done },
                .{ "{\"title\": \"\xc3", .partial },  .{ "{\"title\": \"\xed\xa0", .bad },
                .{ "{\"titl\xed", .bad },             .{ "{\"title\": \"\xf0\x9f", .partial },
                .{ "{\"title\": \"\xc3\"", .bad },    .{ "\n{ \"title\" : \"\\u00e1\" }", .done },
                .{ "{\"title\": \"a\"}\n", .bad },    .{ "{\"title\": \"\\x", .bad },
                .{ &@as([65]u8, @splat(' ')), .bad },
            },
        },
        .{
            \\{"type":"object","properties":{"ok":{"type":"boolean"},"n":{"type":["integer","null"]},"tag":{"enum":["a","ab",1,12]},"list":{"type":"array","items":{"$ref":"#/$defs/P"},"minItems":1,"maxItems":2}},"required":["ok"],"$defs":{"P":{"type":"object","properties":{"x":{"type":"number"}},"required":["x"]}}}
            ,
            &.{
                .{ "{\"ok\":tru", .partial },                 .{ "{\"ok\":true}", .done },
                .{ "{\"n\":4}", .bad },                       .{ "{\"n\":4,\"ok\":false}", .done },
                .{ "{\"n\":4.", .bad },                       .{ "{\"n\":null,", .partial },
                .{ "{\"ok\":true,\"ok", .bad },               .{ "{\"tag\":\"a", .partial },
                .{ "{\"tag\":\"a\",", .partial },             .{ "{\"tag\":\"b", .bad },
                .{ "{\"tag\":12,\"ok\":true}", .done },       .{ "{\"tag\":13", .bad },
                .{ "{\"list\":[]", .bad },                    .{ "{\"list\":[{\"x\":-1.5e3}],\"ok\":true}", .done },
                .{ "{\"list\":[{\"x\":1},{\"x\":2},", .bad }, .{ "{\"list\":[{}", .bad },
            },
        },
        .{
            \\{"anyOf":[{"type":"integer"},{"type":"array","items":{}},{"const":"no"}]}
            ,
            &.{ .{ "12", .done }, .{ "01", .bad }, .{ "[1, {\"a\": [null]}]", .done }, .{ "\"n", .partial }, .{ "\"no\"", .done }, .{ "{", .bad } },
        },
        // a tree, which goes back to itself with every child
        .{
            \\{"$ref":"#/$defs/N","$defs":{"N":{"type":"object","properties":{"v":{"type":"integer"},"children":{"anyOf":[{"type":"null"},{"type":"array","items":{"$ref":"#/$defs/N"}}]}},"required":["v"]}}}
            ,
            &.{ .{ "{\"v\":1,\"children\":[{\"v\":2,\"children\":[{\"v\":3}]},{\"v\":4,\"children\":null}]}", .done }, .{ "{\"v\":1,\"children\":[{\"v\":2,\"children\":[{\"children\":[]}", .bad }, .{ "{\"v\":1,\"children\":[{\"v\":2,\"children\":[{", .partial } },
        },
        // one that never gets anywhere, and one whose two alternatives are the same up to the end of the text
        .{
            \\{"anyOf":[{"$ref":"#"},{"$ref":"#"}]}
            ,
            &.{.{ "", .bad }},
        },
        .{
            \\{"anyOf":[{"type":"object","properties":{"a":{"$ref":"#"}}},{"type":"object","properties":{"a":{"$ref":"#"},"b":{}}}]}
            ,
            &.{ .{ "{\"a\":{\"a\":{\"a\":{\"a\":{\"a\":{\"a\":{\"a\":{\"a\":{\"a\":{\"a\":{\"a\":{\"a\":{\"a\":{\"a\":{\"a\":{\"a\":{\"a\":{\"a\":{\"a\":{", .partial }, .{ "{\"a\":{\"a\":{\"b\":1}}}", .done } },
        },
    };
    for (cases) |c| {
        const schema = try std.json.parseFromSliceLeaky(Value, arena.allocator(), c[0], .{ .parse_numbers = false });
        for (c[1]) |x| std.testing.expectEqual(x[1], check(schema, x[0])) catch |e| {
            std.debug.print("text: {s}\n", .{x[0]});
            return e;
        };
    }
}
