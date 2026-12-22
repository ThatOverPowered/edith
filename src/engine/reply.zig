//! A turn of Muse as content blocks: messages to=self are thinking, to=commentary and to=user text, and to a tool, a
//! tool_use. It also says which tokens may come next, so that the format and what the request demands always hold.
const std = @import("std");
const api = @import("api.zig");
const chat = @import("chat.zig");
const schema = @import("schema.zig");
const search = @import("search.zig");
const tk = @import("tokenizer.zig");
const Value = std.json.Value;
const Writer = std.Io.Writer;
const get = chat.get;
const str = chat.str;

pub const Stop = union(enum) {
    end_turn,
    tool_use,
    max_tokens,
    window, // the context is full
    sequence: []const u8,
    search: []const u8, // the model wants this query searched; the turn goes on with the results

    /// In the words of the API.
    pub fn name(s: Stop) []const u8 {
        return switch (s) {
            .end_turn, .search => "end_turn",
            .tool_use => "tool_use",
            .max_tokens => "max_tokens",
            .window => "model_context_window_exceeded",
            .sequence => "stop_sequence",
        };
    }
};

const calls_open = "<atem:function_calls>";
const calls_close = "</atem:function_calls>";
const invoke_open = "<atem:invoke name=\"";
const invoke_close = "</atem:invoke>";
const param_open = "<atem:parameter name=\"";
const param_close = "</atem:parameter>";

pub const Usage = struct { prompt: u32 = 0, cached: u32 = 0, output: u32 = 0, searches: u32 = 0 };

pub const Reply = struct {
    a: std.mem.Allocator, // an arena that lives as long as the reply
    t: *const tk.Tokenizer,
    r: *const api.Request,
    out: *std.ArrayList(u8), // bytes for the client
    out_gpa: std.mem.Allocator,
    rng: std.Random,
    usage: Usage = .{},

    state: enum { role, header, thinking, text, tool } = .header,
    final: bool = false, // the text is to=user
    head: std.ArrayList(u8) = .empty,
    hold: std.ArrayList(u8) = .empty, // read and not sent yet
    force: std.ArrayList(u32) = .empty,
    forced_at: usize = 0,
    options: ?[]const []const u8 = null, // who the next message may go to; null: anyone
    whole: std.ArrayList(u8) = .empty, // the final text, for the schema
    looked: usize = no_look, // the length of `whole` that the two below are about
    inside: bool = false, // it ends inside a string without restrictions
    starts: []Start = &.{}, // whether it can go on with each byte, and then with each pair of them
    calls: u32 = 0,

    at: enum { outside, params, value } = .outside,
    complete: bool = false, // the block of calls is closed
    first_param: bool = true,
    kind: enum { text, json } = .text,
    prop: Value = .null,
    tool: Value = .null, // its definition
    query: ?std.ArrayList(u8) = null, // the call is a web search: its input is kept here

    open: enum { none, thinking, text, tool } = .none,
    index: u32 = 0,
    done: std.ArrayList(u8) = .empty, // finished blocks, when the reply is not streamed
    body: std.ArrayList(u8) = .empty, // the open one
    input_at: usize = 0, // where the input of a call starts in it
    hash: std.hash.Wyhash = .init(0),

    pub fn begin(p: *Reply) !void {
        try p.newHeader();
        if (!p.r.stream) return;
        var w: Writer.Allocating = .init(p.a);
        try w.writer.writeAll("{\"type\":\"message_start\",\"message\":");
        try p.message(&w.writer, "[]", null, null);
        try w.writer.writeByte('}');
        try p.event("message_start", w.written());
        try p.event("ping", "{\"type\":\"ping\"}");
    }

    /// The next tokens, when there is no choice.
    pub fn certain(p: *const Reply) []const u32 {
        return p.force.items[p.forced_at..];
    }

    pub const Filter = struct {
        p: *Reply,
        pub fn f(x: Filter, id: u32) bool {
            return x.p.allows(id);
        }
    };

    const Start = enum(u8) { unknown, good, bad };
    const no_look = std.math.maxInt(usize);

    /// Whether the final text can go on with `piece`. Parsing it for 200,000 candidates is slow: inside a string almost all
    /// fit, and out of it almost all fail at their first or second byte.
    fn fits(p: *Reply, s: Value, piece: []const u8) !bool {
        const n = p.whole.items.len;
        if (p.looked != n) {
            if (p.starts.len == 0) p.starts = try p.a.alloc(Start, 256 + (1 << 16));
            @memset(p.starts, .unknown);
            p.inside = schema.look(s, p.whole.items)[1];
            p.looked = n;
        }
        if (p.inside and std.unicode.utf8ValidateSlice(piece)) {
            for (piece) |b| {
                if (b < 0x20 or b == '"' or b == '\\') break;
            } else return true;
        }
        try p.whole.appendSlice(p.a, piece);
        defer p.whole.shrinkRetainingCapacity(n);
        for (0..@min(2, piece.len)) |k| {
            const x = &p.starts[if (k == 0) piece[0] else 256 + (@as(usize, piece[0]) << 8 | piece[1])];
            if (x.* == .unknown) x.* = if (schema.check(s, p.whole.items[0 .. n + k + 1]) == .bad) .bad else .good;
            if (x.* == .bad) return false;
        }
        return piece.len <= 2 or schema.check(s, p.whole.items) != .bad;
    }

    fn allows(p: *Reply, id: u32) bool {
        const special = p.t.special[id];
        const piece = p.t.pieces[id];
        switch (p.state) {
            .role => return !special,
            .header => {
                const l = p.options orelse return if (special) id == tk.message and p.head.items.len > 4 else true;
                for (l) |o| {
                    if (special) {
                        if (id == tk.message and p.head.items.len == o.len + 4 and std.mem.endsWith(u8, p.head.items, o)) return true;
                    } else if (startsWithBoth(" to=", o, p.head.items, piece)) return true;
                }
                return false;
            },
            .thinking => return !special or id == tk.eom,
            .text => {
                if (!p.final) return !special or id == tk.eom;
                const s = p.r.chat.schema orelse return !special or id == tk.eot;
                if (special) return id == tk.eot and schema.check(s, p.whole.items) == .done;
                return p.fits(s, piece) catch false;
            },
            .tool => {
                if (!special) return !p.complete;
                const called = p.at == .outside and (p.calls > 0 or p.query != null); // it may leave the block of calls open
                if (!p.complete and !called) return false;
                return id == tk.eot or (id == tk.eom and !p.r.one_call and p.r.choice != .tool and p.query == null);
            },
        }
    }

    /// Whether have ++ more is a start of a ++ b.
    fn startsWithBoth(a: []const u8, b: []const u8, have: []const u8, more: []const u8) bool {
        if (have.len + more.len > a.len + b.len) return false;
        for (0..have.len + more.len) |i| {
            const x = if (i < have.len) have[i] else more[i - have.len];
            if (x != (if (i < a.len) a[i] else b[i - a.len])) return false;
        }
        return true;
    }

    fn newHeader(p: *Reply) !void {
        p.state = .header;
        p.head.clearRetainingCapacity();
        const r = p.r;
        var l: std.ArrayList([]const u8) = .empty;
        const owed = p.calls == 0 and p.usage.searches == 0 and (r.choice == .any or r.choice == .tool); // a call the request demands
        const tools = r.choice != .none and r.chat.tools.len > 0;
        // without reasoning, Muse makes up the result instead of calling the tool
        const reason = r.thinking or (tools and !owed);
        if (reason) try l.append(p.a, "self");
        if (tools and !owed and r.chat.schema == null) {
            p.options = null;
            return;
        }
        if ((tools or r.choice == .none) and r.chat.schema == null) try l.append(p.a, "commentary");
        if (tools) {
            if (r.choice == .tool) {
                try l.append(p.a, r.choice.tool);
            } else {
                for (r.chat.tools) |t| try l.append(p.a, str(get(t, "name")).?);
            }
        }
        if (!owed) try l.append(p.a, "user");
        p.options = l.items;
        if (l.items.len == 1) {
            try p.certainText(try std.fmt.allocPrint(p.a, " to={s}", .{l.items[0]}));
            try p.force.append(p.a, tk.message);
        }
    }

    fn certainText(p: *Reply, s: []const u8) !void {
        if (p.forced_at == p.force.items.len) {
            p.force.clearRetainingCapacity();
            p.forced_at = 0;
        }
        try p.t.encode(p.a, s, false, &p.force);
    }

    /// Takes the next token of the turn. Returns why the turn stops, if it does.
    pub fn add(p: *Reply, id: u32) !?Stop {
        p.usage.output += 1;
        if (p.forced_at < p.force.items.len) p.forced_at += 1;
        if (p.t.special[id]) {
            if (try p.control(id)) |s| return s;
        } else {
            const piece = p.t.pieces[id];
            switch (p.state) {
                .role => if (std.mem.endsWith(u8, piece, "assistant")) try p.newHeader(),
                .header => try p.head.appendSlice(p.a, piece),
                .thinking => {
                    try p.hold.appendSlice(p.a, piece);
                    try p.flush(.thinking, p.hold.items.len - tail(p.hold.items));
                },
                .text => if (try p.textIn(piece)) |s| return s,
                .tool => {
                    try p.hold.appendSlice(p.a, piece);
                    try p.toolIn();
                    if (p.complete and p.query != null) try p.force.append(p.a, tk.eot);
                },
            }
        }
        if (p.usage.output >= p.r.max_tokens) return .max_tokens;
        return null;
    }

    fn control(p: *Reply, id: u32) !?Stop {
        switch (id) {
            tk.message => if (p.state == .header) try p.openMessage(),
            tk.eom, tk.eot, tk.end_of_text => {
                try p.closeMessage();
                if (p.query) |q| return .{ .search = queryOf(p.a, q.items) };
                if (id != tk.eom) return if (p.calls > 0) .tool_use else .end_turn;
                if (p.calls > 0 and (p.r.one_call or p.r.choice == .tool)) return .tool_use;
                p.state = .role;
                try p.certainText("");
                try p.force.append(p.a, tk.start);
                try p.t.encode(p.a, "assistant", false, &p.force);
            },
            tk.start => {
                try p.closeMessage();
                p.state = .role;
            },
            else => {},
        }
        return null;
    }

    fn openMessage(p: *Reply) !void {
        const h = std.mem.trim(u8, p.head.items, " \n");
        const to = p.toolName(if (std.mem.startsWith(u8, h, "to=")) std.mem.trim(u8, h[3..], " \"") else "user");
        p.hold.clearRetainingCapacity();
        p.final = false;
        if (std.mem.eql(u8, to, "self")) {
            p.state = .thinking;
        } else if (std.mem.eql(u8, to, "commentary") or std.mem.eql(u8, to, "user")) {
            p.state = .text;
            p.final = to[0] == 'u';
            p.whole.clearRetainingCapacity();
            p.looked = no_look;
        } else {
            p.startCalls();
            // the opening is always the same: it is written for the model
            var w: Writer.Allocating = .init(p.a);
            try w.writer.writeAll(calls_open ++ "\n" ++ invoke_open);
            try chat.escAttr(&w.writer, to);
            try w.writer.writeAll("\">\n");
            try p.certainText(w.written());
        }
    }

    fn startCalls(p: *Reply) void {
        p.state = .tool;
        p.at = .outside;
        p.complete = false;
    }

    fn closeMessage(p: *Reply) !void {
        switch (p.state) {
            .thinking => try p.flush(.thinking, p.hold.items.len - tail(p.hold.items)), // cut short, it may end in half a character
            .text => try p.flush(.text, p.hold.items.len - tail(p.hold.items)),
            .tool => if (p.at != .outside and p.open == .tool) { // cut short: a client must not take it for a whole call
                if (p.r.stream) {
                    if (p.first_param) try p.input("{");
                } else {
                    p.body.shrinkRetainingCapacity(p.input_at);
                    try p.input("{}");
                }
            },
            else => {},
        }
        p.hold.clearRetainingCapacity();
        try p.closeBlock();
    }

    /// Bytes at the end of `s` that are the start of a character.
    fn tail(s: []const u8) usize {
        var n: usize = 0;
        while (n < 3 and n < s.len) {
            n += 1;
            const b = s[s.len - n];
            if (b & 0xC0 == 0x80) continue;
            const len = std.unicode.utf8ByteSequenceLength(b) catch return 0;
            return if (len > n) n else 0;
        }
        return 0;
    }

    /// Bytes at the end of `s` that could be the start of `mark`.
    fn partial(s: []const u8, mark: []const u8) usize {
        var n = @min(s.len, mark.len - 1);
        while (n > 0) : (n -= 1) if (std.mem.endsWith(u8, s, mark[0..n])) return n;
        return 0;
    }

    /// Sends the first `n` bytes held, as a delta of a block of this kind.
    fn flush(p: *Reply, what: enum { thinking, text }, n: usize) !void {
        if (n == 0) return;
        const s = p.hold.items[0..n];
        if (what == .thinking) {
            if (p.r.thinking) {
                try p.openBlock(.thinking);
                p.hash.update(s);
                try p.delta("thinking_delta", "thinking", s);
            }
        } else {
            try p.openBlock(.text);
            try p.delta("text_delta", "text", s);
        }
        p.hold.replaceRangeAssumeCapacity(0, n, "");
    }

    fn textIn(p: *Reply, piece: []const u8) !?Stop {
        try p.hold.appendSlice(p.a, piece);
        if (p.final) try p.whole.appendSlice(p.a, piece);
        var cut: ?usize = null;
        var seq: []const u8 = "";
        for (p.r.stop) |s| if (s.len > 0) if (std.mem.find(u8, p.hold.items, s)) |i| if (cut == null or i < cut.?) {
            cut = i;
            seq = s;
        };
        if (cut) |i| {
            try p.flush(.text, i);
            p.hold.clearRetainingCapacity();
            try p.closeBlock();
            return .{ .sequence = seq };
        }
        // the markup of a call is only text here: a call goes in a message to a tool
        var keep = tail(p.hold.items);
        for (p.r.stop) |s| if (s.len > 0) {
            keep = @max(keep, partial(p.hold.items, s));
        };
        try p.flush(.text, p.hold.items.len - keep);
        return null;
    }

    fn toolIn(p: *Reply) !void {
        while (true) {
            const s = p.hold.items;
            switch (p.at) {
                .outside => {
                    // a search stops the turn, and some requests admit one call only
                    if (p.query != null or (p.calls > 0 and (p.r.one_call or p.r.choice == .tool))) {
                        const rest = "\n" ++ calls_close;
                        p.complete = !std.mem.startsWith(u8, rest, s) or s.len == rest.len;
                        if (!p.complete and p.certain().len == 0) try p.certainText(rest[s.len..]);
                        return;
                    }
                    const o = std.mem.find(u8, s, invoke_open);
                    if (std.mem.find(u8, s, calls_close)) |i| if (o == null or i < o.?) {
                        p.complete = true;
                        return;
                    };
                    const i = (o orelse return) + invoke_open.len;
                    const j = std.mem.findPos(u8, s, i, "\">") orelse return;
                    try p.startCall(try unescape(p.a, s[i..j]));
                    p.drop(j + 2);
                },
                .params => {
                    const o = std.mem.find(u8, s, param_open);
                    const e = std.mem.find(u8, s, invoke_close);
                    if (e != null and (o == null or e.? < o.?)) {
                        p.drop(e.? + invoke_close.len);
                        try p.endCall();
                        continue;
                    }
                    const i = (o orelse return) + param_open.len;
                    const j = std.mem.findPos(u8, s, i, "\">") orelse return;
                    try p.startValue(try unescape(p.a, s[i..j]));
                    p.drop(j + 2);
                },
                .value => {
                    var end_at: ?usize = std.mem.find(u8, s, param_close);
                    const over = while (end_at) |i| : (end_at = std.mem.findPos(u8, s, i + 1, param_close)) {
                        if (closes(s[i + param_close.len ..]) orelse break false) break true;
                    } else false;
                    if (over) {
                        try p.endValue(s[0..end_at.?]);
                        p.drop(end_at.? + param_close.len);
                        continue;
                    }
                    if (p.kind == .text) {
                        const n = end_at orelse s.len - @max(tail(s), partial(s, param_close));
                        if (n > 0) {
                            try p.input(try escaped(p.a, s[0..n]));
                            p.drop(n);
                        }
                    }
                    return;
                },
            }
        }
    }

    /// Whether a closing mark followed by `after` ends the value; false in code that quotes this format. null: too soon.
    fn closes(after: []const u8) ?bool {
        const s = std.mem.trimStart(u8, after, " \t\r\n");
        for ([_][]const u8{ param_open, invoke_close }) |m| {
            if (std.mem.startsWith(u8, s, m)) return true;
            if (std.mem.startsWith(u8, m, s)) return null;
        }
        return false;
    }

    fn drop(p: *Reply, n: usize) void {
        p.hold.replaceRangeAssumeCapacity(0, n, "");
    }

    fn toolName(p: *const Reply, name: []const u8) []const u8 {
        return offered(p.r.chat.tools, name);
    }

    /// Muse can write Bash.Bash or Bash.command: it is the tool before the dot, unless some tool's name goes on like that.
    fn offered(tools: []const Value, name: []const u8) []const u8 {
        const dot = std.mem.findScalar(u8, name, '.') orelse return name;
        var found = false;
        var longer = false;
        for (tools) |t| {
            const x = str(get(t, "name")) orelse "";
            if (std.mem.eql(u8, x, name)) return name;
            found = found or std.mem.eql(u8, x, name[0..dot]);
            longer = longer or std.mem.startsWith(u8, x, name[0 .. dot + 1]);
        }
        return if (found and (!longer or std.mem.eql(u8, name[0..dot], name[dot + 1 ..]))) name[0..dot] else name;
    }

    fn startCall(p: *Reply, written: []const u8) !void {
        const name = p.toolName(written);
        p.at = .params;
        p.first_param = true;
        p.tool = .null;
        if (p.r.web_search) |w| if (std.mem.eql(u8, name, str(get(w, "name")) orelse "web_search")) {
            p.query = .empty;
            return;
        };
        for (p.r.chat.tools) |t| if (std.mem.eql(u8, name, str(get(t, "name")) orelse "")) {
            p.tool = t;
        };
        try p.closeBlock();
        p.open = .tool;
        p.calls += 1;
        var w: Writer.Allocating = .init(p.a);
        try w.writer.print("{{\"type\":\"tool_use\",\"id\":\"toolu_{x:0>24}\",\"name\":", .{p.rng.int(u96)});
        try chat.jsonString(&w.writer, name);
        try p.startBlock(w.written(), ",\"input\":", "{}");
    }

    fn endCall(p: *Reply) !void {
        try p.input(if (p.first_param) "{}" else "}");
        p.at = .outside;
        if (p.query == null) try p.closeBlock();
    }

    fn startValue(p: *Reply, key: []const u8) !void {
        const s = get(p.tool, "input_schema") orelse Value.null;
        p.prop = if (get(s, "properties")) |x| get(x, key) orelse .null else .null;
        p.kind = if (p.query != null or onlyText(p.prop, s)) .text else .json;
        p.at = .value;
        var w: Writer.Allocating = .init(p.a);
        try w.writer.writeAll(if (p.first_param) "{" else ", ");
        p.first_param = false;
        try chat.jsonString(&w.writer, key);
        try w.writer.writeAll(if (p.kind == .text) ": \"" else ": ");
        try p.input(w.written());
    }

    fn endValue(p: *Reply, s: []const u8) !void {
        p.at = .params;
        if (p.kind == .text) {
            try p.input(try escaped(p.a, s));
            return p.input("\"");
        }
        try p.input(try typed(p.a, s, p.prop, get(p.tool, "input_schema") orelse .null));
    }

    /// A piece of the input of the call, as JSON text.
    fn input(p: *Reply, s: []const u8) !void {
        if (p.query) |*q| return q.appendSlice(p.a, s);
        if (p.open == .tool) try p.delta("input_json_delta", "partial_json", s);
    }

    fn openBlock(p: *Reply, what: @FieldType(Reply, "open")) !void {
        if (p.open == what) return;
        try p.closeBlock();
        p.open = what;
        if (what == .thinking) try p.startBlock("{\"type\":\"thinking\"", ",\"signature\":\"\",\"thinking\":", "\"\"") else try p.startBlock("{\"type\":\"text\"", ",\"text\":", "\"\"");
    }

    fn startBlock(p: *Reply, head: []const u8, field: []const u8, empty: []const u8) !void {
        if (p.r.stream) {
            return p.event("content_block_start", try std.fmt.allocPrint(p.a, "{{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{s}{s}{s}}}}}", .{ p.index, head, field, empty }));
        }
        p.body.clearRetainingCapacity();
        try p.body.appendSlice(p.a, head);
        try p.body.appendSlice(p.a, if (p.open == .thinking) ",\"thinking\":" else field);
        if (p.open != .tool) try p.body.append(p.a, '"');
        p.input_at = p.body.items.len;
    }

    fn delta(p: *Reply, ty: []const u8, field: []const u8, s: []const u8) !void {
        if (s.len == 0) return;
        if (!p.r.stream) return p.body.appendSlice(p.a, if (p.open == .tool) s else try escaped(p.a, s));
        var w: Writer.Allocating = .init(p.a);
        try w.writer.print("{{\"type\":\"content_block_delta\",\"index\":{d},\"delta\":{{\"type\":\"{s}\",\"{s}\":", .{ p.index, ty, field });
        try chat.jsonString(&w.writer, s);
        try w.writer.writeAll("}}");
        try p.event("content_block_delta", w.written());
    }

    fn closeBlock(p: *Reply) !void {
        if (p.open == .none) return;
        defer p.open = .none;
        var sig: [48]u8 = undefined;
        if (p.open == .thinking) { // the client sends it back as it is; nobody checks it
            const h = p.hash.final();
            const raw: [4]u64 = .{ h, ~h, h *% 0x9E3779B97F4A7C15, h ^ 0x5851F42D4C957F2D };
            const s = std.base64.standard.Encoder.encode(&sig, std.mem.asBytes(&raw));
            if (p.r.stream) {
                try p.delta("signature_delta", "signature", s);
            } else {
                try p.body.appendSlice(p.a, "\",\"signature\":\"");
                try p.body.appendSlice(p.a, s);
            }
        }
        if (p.r.stream) {
            try p.event("content_block_stop", try std.fmt.allocPrint(p.a, "{{\"type\":\"content_block_stop\",\"index\":{d}}}", .{p.index}));
        } else try p.finishBody(if (p.open == .tool) "}" else "\"}");
        p.index += 1;
    }

    fn finishBody(p: *Reply, close: []const u8) !void {
        if (p.done.items.len > 0) try p.done.append(p.a, ',');
        try p.done.appendSlice(p.a, p.body.items);
        try p.done.appendSlice(p.a, close);
    }

    /// A block that goes out whole: those of a web search.
    fn wholeBlock(p: *Reply, json: []const u8) !void {
        if (p.r.stream) {
            try p.event("content_block_start", try std.fmt.allocPrint(p.a, "{{\"type\":\"content_block_start\",\"index\":{d},\"content_block\":{s}}}", .{ p.index, json }));
            try p.event("content_block_stop", try std.fmt.allocPrint(p.a, "{{\"type\":\"content_block_stop\",\"index\":{d}}}", .{p.index}));
        } else {
            p.body.clearRetainingCapacity();
            try p.body.appendSlice(p.a, json);
            try p.finishBody("");
        }
        p.index += 1;
    }

    /// The results of the search the turn stopped for; `err` is an error code of the API. Returns the text for the prompt.
    pub fn searched(p: *Reply, query: []const u8, results: []const search.Result, err: ?[]const u8) ![]const u8 {
        p.query = null;
        p.usage.searches += 1;
        const id = p.rng.int(u96);
        var w: Writer.Allocating = .init(p.a);
        try w.writer.print("{{\"type\":\"server_tool_use\",\"id\":\"srvtoolu_{x:0>24}\",\"name\":\"web_search\",\"input\":{{\"query\":", .{id});
        try chat.jsonString(&w.writer, query);
        try w.writer.writeAll("}}");
        try p.wholeBlock(w.written());
        w.clearRetainingCapacity();
        try w.writer.print("{{\"type\":\"web_search_tool_result\",\"tool_use_id\":\"srvtoolu_{x:0>24}\",\"content\":", .{id});
        if (err) |e| {
            try w.writer.print("{{\"type\":\"web_search_tool_result_error\",\"error_code\":\"{s}\"}}", .{e});
        } else {
            for (results, 0..) |x, i| {
                try w.writer.writeAll(if (i == 0) "[{\"type\":\"web_search_result\",\"title\":" else ",{\"type\":\"web_search_result\",\"title\":");
                try chat.jsonString(&w.writer, x.title);
                try w.writer.writeAll(",\"url\":");
                try chat.jsonString(&w.writer, x.url);
                try w.writer.writeAll(",\"encrypted_content\":");
                try chat.jsonString(&w.writer, x.snippet);
                try w.writer.writeAll(",\"page_age\":");
                if (x.age) |g| try chat.jsonString(&w.writer, g) else try w.writer.writeAll("null");
                try w.writer.writeByte('}');
            }
            try w.writer.writeAll(if (results.len == 0) "[]" else "]");
        }
        try w.writer.writeByte('}');
        try p.wholeBlock(w.written());
        try p.newHeader();
        var f: Writer.Allocating = .init(p.a);
        if (err) |e| try f.writer.print("The search failed: {s}.", .{e}) else try search.format(&f.writer, results);
        w.clearRetainingCapacity();
        try w.writer.writeAll("<|start|>tool web_search<|message|><tool_output name=\"web_search\">\n");
        try chat.esc(&w.writer, f.written());
        try w.writer.writeAll("\n</tool_output><|eot|><|start|>assistant");
        return w.written();
    }

    pub fn end(p: *Reply, stop: Stop) !void {
        if (p.state == .tool or p.state == .text or p.state == .thinking) try p.closeMessage();
        const reason = stop.name();
        const seq: ?[]const u8 = if (stop == .sequence) stop.sequence else null;
        var w: Writer.Allocating = .init(p.a);
        if (!p.r.stream) {
            try p.message(&w.writer, try std.fmt.allocPrint(p.a, "[{s}]", .{p.done.items}), reason, seq);
            return p.out.appendSlice(p.out_gpa, w.written());
        }
        try w.writer.print("{{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{s}\",\"stop_sequence\":", .{reason});
        if (seq) |s| try chat.jsonString(&w.writer, s) else try w.writer.writeAll("null");
        try w.writer.writeAll("},\"usage\":");
        try p.writeUsage(&w.writer);
        try w.writer.writeByte('}');
        try p.event("message_delta", w.written());
        try p.event("message_stop", "{\"type\":\"message_stop\"}");
    }

    fn message(p: *Reply, w: *Writer, content: []const u8, reason: ?[]const u8, seq: ?[]const u8) !void {
        try w.print("{{\"id\":\"msg_{x:0>24}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":", .{p.rng.int(u96)});
        try chat.jsonString(w, p.r.model);
        try w.print(",\"content\":{s},\"stop_reason\":", .{content});
        if (reason) |x| try chat.jsonString(w, x) else try w.writeAll("null");
        try w.writeAll(",\"stop_sequence\":");
        if (seq) |x| try chat.jsonString(w, x) else try w.writeAll("null");
        try w.writeAll(",\"usage\":");
        try p.writeUsage(w);
        try w.writeByte('}');
    }

    fn writeUsage(p: *const Reply, w: *Writer) !void {
        const u = p.usage;
        try w.print("{{\"input_tokens\":{d},\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":{d},\"output_tokens\":{d}", .{ u.prompt - u.cached, u.cached, u.output });
        if (u.searches > 0) try w.print(",\"server_tool_use\":{{\"web_search_requests\":{d}}}", .{u.searches});
        try w.writeByte('}');
    }

    fn event(p: *Reply, name: []const u8, data: []const u8) !void {
        for ([_][]const u8{ "event: ", name, "\ndata: ", data, "\n\n" }) |s| try p.out.appendSlice(p.out_gpa, s);
    }
};

fn queryOf(a: std.mem.Allocator, json: []const u8) []const u8 {
    const v = std.json.parseFromSliceLeaky(Value, a, json, .{}) catch return "";
    return std.mem.trim(u8, str(get(v, "query")) orelse "", " \n");
}

/// What goes between the quotes of a JSON string.
fn escaped(a: std.mem.Allocator, s: []const u8) ![]const u8 {
    var w: Writer.Allocating = .init(a);
    try chat.jsonString(&w.writer, s);
    return w.written()[1 .. w.written().len - 1];
}

fn unescape(a: std.mem.Allocator, s: []const u8) ![]const u8 {
    var x: []const u8 = try a.dupe(u8, s);
    for ([_][2][]const u8{ .{ "&quot;", "\"" }, .{ "&#39;", "'" }, .{ "&lt;", "<" }, .{ "&gt;", ">" }, .{ "&amp;", "&" } }) |r| {
        if (std.mem.find(u8, x, r[0]) != null) x = try std.mem.replaceOwned(u8, a, x, r[0], r[1]);
    }
    return x;
}

const Types = packed struct { string: bool = false, number: bool = false, boolean: bool = false, object: bool = false, array: bool = false, null: bool = false };

/// The JSON types a property admits, as far as its schema says.
fn types(p: Value, root: Value, depth: u32) Types {
    var t = Types{};
    if (depth > 8 or p != .object) return t;
    if (str(get(p, "$ref"))) |r| return types(schema.resolve(root, r) orelse return t, root, depth + 1);
    if (get(p, "type")) |x| switch (x) {
        .string => |s| t = named(s),
        .array => |l| for (l.items) |y| {
            t = merge(t, named(str(y) orelse ""));
        },
        else => {},
    } else for ([_][]const u8{ "anyOf", "oneOf", "allOf" }) |k| if (get(p, k)) |l| if (l == .array) {
        for (l.array.items) |y| t = merge(t, types(y, root, depth + 1));
    };
    if (@as(u6, @bitCast(t)) == 0) {
        if (get(p, "enum")) |l| if (l == .array) for (l.array.items) |y| {
            t = merge(t, of(y));
        };
        if (get(p, "const")) |y| t = of(y);
        if (get(p, "properties") != null) t.object = true;
        if (get(p, "items") != null) t.array = true;
    }
    return t;
}

fn merge(a: Types, b: Types) Types {
    return @bitCast(@as(u6, @bitCast(a)) | @as(u6, @bitCast(b)));
}

fn named(s: []const u8) Types {
    var t = Types{};
    if (std.mem.eql(u8, s, "integer")) t.number = true;
    inline for (@typeInfo(Types).@"struct".field_names) |f| if (std.mem.eql(u8, s, f)) {
        @field(t, f) = true;
    };
    return t;
}

fn of(v: Value) Types {
    return switch (v) {
        .string => .{ .string = true },
        .bool => .{ .boolean = true },
        .null => .{ .null = true },
        .object => .{ .object = true },
        .array => .{ .array = true },
        else => .{ .number = true },
    };
}

fn onlyText(p: Value, root: Value) bool {
    return @as(u6, @bitCast(types(p, root, 0))) == @as(u6, @bitCast(Types{ .string = true }));
}

/// A value as the JSON its schema asks for. What does not fit goes as a string: the client tells the model.
fn typed(a: std.mem.Allocator, raw: []const u8, p: Value, root: Value) ![]const u8 {
    const want = types(p, root, 0);
    const free = @as(u6, @bitCast(want)) == 0; // nothing known about it
    const s = std.mem.trim(u8, raw, " \t\r\n");
    const py = [_][2][]const u8{ .{ "True", "true" }, .{ "False", "false" }, .{ "None", "null" } };
    const text = for (py) |x| {
        if (std.mem.eql(u8, s, x[0])) break x[1];
    } else s;
    var w: Writer.Allocating = .init(a);
    if (std.json.parseFromSliceLeaky(Value, a, text, .{ .parse_numbers = false })) |v| {
        const got = of(v);
        if (!got.string and (free or @as(u6, @bitCast(got)) & @as(u6, @bitCast(want)) != 0)) {
            try chat.json(&w.writer, v);
            return w.written();
        }
        if (got.string and !want.string and !free) { // "42" with its quotes
            const inner = std.json.parseFromSliceLeaky(Value, a, v.string, .{ .parse_numbers = false }) catch Value{ .null = {} };
            if (@as(u6, @bitCast(of(inner))) & @as(u6, @bitCast(want)) != 0) {
                try chat.json(&w.writer, inner);
                return w.written();
            }
        }
    } else |_| {}
    try chat.jsonString(&w.writer, raw);
    return w.written();
}

test "a closing mark inside a value" {
    try std.testing.expectEqual(true, Reply.closes("\n" ++ param_open ++ "b\">1"));
    try std.testing.expectEqual(true, Reply.closes("\n" ++ invoke_close));
    try std.testing.expectEqual(null, Reply.closes("\n"));
    try std.testing.expectEqual(null, Reply.closes("\n</atem:in"));
    try std.testing.expectEqual(false, Reply.closes("\";"));
    try std.testing.expectEqual(false, Reply.closes("\n\n" ++ param_close));
}

test "a tool name with something after a dot" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const tools = (try std.json.parseFromSliceLeaky(Value, arena.allocator(),
        \\[{"name": "Bash"}, {"name": "git"}, {"name": "git.log"}]
    , .{})).array.items;
    for ([_][2][]const u8{ .{ "Bash", "Bash" }, .{ "Bash.Bash", "Bash" }, .{ "Bash.command", "Bash" }, .{ "git.log", "git.log" }, .{ "git.git", "git" }, .{ "git.push", "git.push" }, .{ "Other.x", "Other.x" } }) |c| {
        try std.testing.expectEqualStrings(c[1], Reply.offered(tools, c[0]));
    }
}

/// The reply to a message of Muse, whose bytes are tokens except that it arrives in two pieces cut at `at`.
fn replyTo(a: std.mem.Allocator, t: *tk.Tokenizer, r: *const api.Request, to: []const u8, text: []const u8, at: usize) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var prng: std.Random.DefaultPrng = .init(1);
    var p = Reply{ .a = a, .t = t, .r = r, .out = &out, .out_gpa = a, .rng = prng.random() };
    try p.begin();
    for (to) |b| try std.testing.expectEqual(null, try p.add(b));
    try std.testing.expectEqual(null, try p.add(tk.message));
    while (p.certain().len > 0) try std.testing.expectEqual(null, try p.add(p.certain()[0]));
    t.pieces[256] = text[0..at];
    t.pieces[257] = text[at..];
    for ([_]u32{ 256, 257 }) |id| if (try p.add(id)) |s| {
        try p.end(s);
        return out.items;
    };
    try p.end((try p.add(tk.eot)).?);
    return out.items;
}

test "a message is the same wherever its tokens end" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var t = tk.Tokenizer{ .arena = .init(a), .pieces = try a.alloc([]const u8, tk.message + 1), .special = try a.alloc(bool, tk.message + 1), .flags = try a.alloc(u16, 0x10000) };
    @memset(t.flags, 0);
    for (t.pieces, t.special, 0..) |*p, *s, i| {
        p.* = if (i < 256) try a.dupe(u8, &.{@intCast(i)}) else "";
        s.* = i >= 200000;
    }
    for (&t.byte_tok, 0..) |*x, i| x.* = @intCast(i);
    const tools = (try std.json.parseFromSliceLeaky(Value, a,
        \\[{"name":"f","input_schema":{"type":"object","properties":{"a":{"type":"string"},"n":{"type":"integer"}}}}]
    , .{ .parse_numbers = false })).array.items;
    const one_and_two = invoke_close ++ "\n" ++ invoke_open ++ "f\">\n" ++ invoke_close ++ "\n" ++ calls_close;
    const Case = struct { to: []const u8, text: []const u8, stop: []const []const u8 = &.{}, one_call: bool = false, want: []const u8 };
    for ([_]Case{
        .{ .to = " to=f", .text = param_open ++ "a\">ma\u{f1}ana \"x\"" ++ param_close ++ "\n" ++ param_open ++ "n\">42" ++ param_close ++ "\n" ++ invoke_close ++ "\n" ++ calls_close, .want = "\"input\":{\"a\": \"ma\u{f1}ana \\\"x\\\"\", \"n\": 42}}],\"stop_reason\":\"tool_use\"" },
        // a value that writes the mark that closes it, and a text that quotes the markup of a call
        .{ .to = " to=f", .text = param_open ++ "a\">s = \"" ++ param_close ++ "\";" ++ param_close ++ "\n" ++ invoke_close ++ "\n" ++ calls_close, .want = "\"input\":{\"a\": \"s = \\\"" ++ param_close ++ "\\\";\"}}]" },
        .{ .to = " to=user", .text = "Use " ++ calls_open ++ "\n" ++ invoke_open ++ "f\">\u{1F600}", .want = "\"text\":\"Use " ++ calls_open ++ "\\n<atem:invoke name=\\\"f\\\">\u{1F600}\"}],\"stop_reason\":\"end_turn\"" },
        // two calls in a message, and only the first when the request admits no more
        .{ .to = " to=f", .text = one_and_two, .want = "\"input\":{}},{\"type\":\"tool_use\"" },
        .{ .to = " to=f", .text = one_and_two, .one_call = true, .want = "\"input\":{}}],\"stop_reason\":\"tool_use\"" },
        .{ .to = " to=user", .text = "one STOP two", .stop = &.{"STOP"}, .want = "\"text\":\"one \"}],\"stop_reason\":\"stop_sequence\"" },
    }) |x| {
        for ([_]bool{ false, true }) |thinking| {
            const r = api.Request{ .chat = .{ .messages = &.{}, .tools = tools }, .stop = x.stop, .one_call = x.one_call, .thinking = thinking };
            for (0..x.text.len + 1) |at| {
                const got = try replyTo(a, &t, &r, x.to, x.text, at);
                if (std.mem.find(u8, got, x.want) == null) {
                    std.debug.print("cut at {d}: {s}\n", .{ at, got });
                    return error.TestUnexpectedResult;
                }
            }
        }
    }
    // cut by max_tokens in the middle of a character: what goes out is still text
    const text = "a\u{1F600}\u{f1}";
    for (0..text.len + 1) |at| {
        const r = api.Request{ .chat = .{ .messages = &.{}, .tools = tools }, .max_tokens = @intCast(" to=user".len + 2) };
        const got = try replyTo(a, &t, &r, " to=user", text[0..at], at);
        try std.testing.expect(std.unicode.utf8ValidateSlice(got) and std.mem.find(u8, got, "max_tokens") != null);
    }
}

test "what fits a schema is the same with the shortcuts as parsing the whole text" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const s = try std.json.parseFromSliceLeaky(Value, a,
        \\{"type":"object","properties":{"t":{"type":"string"},"k":{"enum":["one","two"]},"n":{"anyOf":[{"type":"integer"},{"type":"string"}]}},"required":["t"]}
    , .{ .parse_numbers = false });
    var p: Reply = undefined;
    p.a = a;
    p.whole = .empty;
    p.starts = &.{};
    const pieces = [_][]const u8{ "a", " the", "\"", "\",", "\", \"", "\\", "\\n", "\n", "\u{f1}", "\xc3", "\xb1", "\xed\xa0", "{", "{\"", "{\"t\":", "}", "on", "tw", ":", ": ", "1", "12", "\"}", "  ", "k\": \"", "\x7f" };
    const text = "{\"t\": \"a\u{f1}\\n\", \"k\": \"two\", \"n\": \"x\"}";
    for (0..text.len + 1) |n| {
        p.whole.clearRetainingCapacity();
        try p.whole.appendSlice(a, text[0..n]);
        p.looked = Reply.no_look;
        for (pieces) |x| {
            const want = schema.check(s, try std.mem.concat(a, u8, &.{ text[0..n], x })) != .bad;
            std.testing.expectEqual(want, try p.fits(s, x)) catch |e| {
                std.debug.print("{s} + {s}\n", .{ text[0..n], x });
                return e;
            };
        }
    }
}

test "a value takes the type its schema asks for" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const root = try std.json.parseFromSliceLeaky(Value, a,
        \\{"i":{"type":"integer"},"b":{"type":"boolean"},"s":{"type":"string"},"n":{"type":["string","null"]},"l":{"$ref":"#/$defs/L"},"any":{},"u":{"anyOf":[{"type":"integer"},{"type":"boolean"}]},"$defs":{"L":{"type":"array"}}}
    , .{ .parse_numbers = false });
    for ([_][3][]const u8{
        .{ "i", "42", "42" },          .{ "i", "\"42\"", "42" },         .{ "i", "many", "\"many\"" },
        .{ "b", "True", "true" },      .{ "b", "False", "false" },       .{ "n", "None", "null" },
        .{ "s", "42", "\"42\"" },      .{ "s", "True", "\"True\"" },     .{ "l", "[1, 2]", "[1, 2]" },
        .{ "l", "\"[1]\"", "[1]" },    .{ "any", "{\"k\": 1}", "{\"k\": 1}" }, .{ "any", "word", "\"word\"" },
        .{ "u", "\"true\"", "true" },
    }) |x| std.testing.expectEqualStrings(x[2], try typed(a, x[1], get(root, x[0]).?, root)) catch |e| {
        std.debug.print("{s}: {s}\n", .{ x[0], x[1] });
        return e;
    };
}
