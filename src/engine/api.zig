//! What a /v1/messages request asks for.
const std = @import("std");
const chat = @import("chat.zig");
const schema = @import("schema.zig");
const Value = std.json.Value;
const get = chat.get;
const str = chat.str;

const search_tool =
    \\{{"name":"{s}","description":"Searches the web and returns the title, URL and a snippet of each result.","input_schema":{{"type":"object","properties":{{"query":{{"type":"string","description":"What to search for"}}}},"required":["query"],"additionalProperties":false}}}}
;

pub const ToolChoice = union(enum) { auto, any, none, tool: []const u8 };

pub const Request = struct {
    chat: chat.Request,
    model: []const u8 = "muse",
    max_tokens: u32 = 32000,
    stream: bool = false,
    thinking: bool = false, // the client wants to see (and send back) the reasoning
    temperature: f32 = 1,
    top_p: f32 = 0.95,
    top_k: u32 = 64,
    seed: ?u64 = null,
    stop: []const []const u8 = &.{},
    choice: ToolChoice = .auto,
    one_call: bool = false, // disable_parallel_tool_use
    web_search: ?Value = null, // the server tool, if it was offered

    /// `body` must outlive the request. Unknown fields are ignored: they change with every version of Claude Code.
    pub fn parse(a: std.mem.Allocator, body: []const u8) !Request {
        if (tooDeep(body)) return error.InvalidJson;
        const v = std.json.parseFromSliceLeaky(Value, a, body, .{ .parse_numbers = false }) catch |e| return if (e == error.OutOfMemory) e else error.InvalidJson;
        if (v != .object) return error.InvalidJson;
        const ms = get(v, "messages") orelse return error.MissingMessages;
        if (ms != .array or ms.array.items.len == 0) return error.MissingMessages;
        for (ms.array.items) |m| {
            const c = get(m, "content") orelse return error.MissingContent;
            if (str(get(m, "role")) == null or (c != .string and c != .array)) return error.MissingContent;
        }
        var r = Request{ .chat = .{ .messages = ms.array.items, .system = get(v, "system") } };
        r.model = str(get(v, "model")) orelse r.model;
        r.stream = chat.isTrue(get(v, "stream"));
        if (try num(u32, get(v, "max_tokens"))) |x| r.max_tokens = x;
        if (try num(f32, get(v, "temperature"))) |x| r.temperature = x;
        if (try num(f32, get(v, "top_p"))) |x| r.top_p = x;
        if (try num(u32, get(v, "top_k"))) |x| r.top_k = x;
        r.seed = try num(u64, get(v, "seed"));
        if (get(v, "thinking")) |t| r.thinking = !std.mem.eql(u8, str(get(t, "type")) orelse "", "disabled");
        if (get(v, "output_config")) |o| {
            if (str(get(o, "effort"))) |e| r.chat.effort = .parse(e);
            if (get(o, "format")) |f| if (std.mem.eql(u8, str(get(f, "type")) orelse "", "json_schema")) {
                r.chat.schema = get(f, "schema");
            };
        }
        if (get(v, "stop_sequences")) |s| if (s == .array) {
            const l = try a.alloc([]const u8, s.array.items.len);
            for (s.array.items, l) |x, *o| o.* = str(x) orelse return error.InvalidStopSequence;
            r.stop = l;
        };
        if (get(v, "tools")) |ts| if (ts == .array) {
            var l: std.ArrayList(Value) = .empty;
            for (ts.array.items) |t| {
                if (std.mem.startsWith(u8, str(get(t, "type")) orelse "", "web_search_")) {
                    r.web_search = t; // the model sees a function like any other, and the server runs it
                    try l.append(a, try std.json.parseFromSliceLeaky(Value, a, try std.fmt.allocPrint(a, search_tool, .{str(get(t, "name")) orelse "web_search"}), .{ .parse_numbers = false }));
                } else {
                    if (str(get(t, "name")) == null) return error.InvalidTool;
                    try l.append(a, t);
                }
            }
            r.chat.tools = l.items;
        };
        // tools defined halfway through the conversation (an MCP server that connects late): one more that loads later
        for (ms.array.items) |m| for (chat.items(get(m, "content"))) |b| {
            const def = get(get(b, "tool") orelse continue, "definition") orelse continue;
            if (!std.mem.eql(u8, str(get(b, "type")) orelse "", "tool_addition")) continue;
            const name = str(get(def, "name")) orelse return error.InvalidTool;
            if (def != .object or chat.toolNamed(r.chat.tools, name) != null) continue;
            var late = Value{ .object = try def.object.clone(a) };
            try late.object.put(a, "defer_loading", .{ .bool = true });
            r.chat.tools = try std.mem.concat(a, Value, &.{ r.chat.tools, &.{late} });
        };
        if (get(v, "tool_choice")) |t| {
            const ty = str(get(t, "type")) orelse "auto";
            if (std.mem.eql(u8, ty, "any")) r.choice = .any;
            if (std.mem.eql(u8, ty, "none")) r.choice = .none;
            if (std.mem.eql(u8, ty, "tool")) r.choice = .{ .tool = str(get(t, "name")) orelse return error.InvalidTool };
            r.one_call = chat.isTrue(get(t, "disable_parallel_tool_use"));
        }
        if (r.chat.tools.len == 0 and (r.choice == .any or r.choice == .tool)) return error.NoTools;
        if (r.chat.schema) |s| if (schema.check(s, "") == .bad) return error.ImpossibleSchema;
        if (r.choice == .tool and chat.toolNamed(r.chat.tools, r.choice.tool) == null) return error.UnknownTool;
        return r;
    }

    pub fn prompt(r: *const Request, a: std.mem.Allocator) ![]const u8 {
        var w: std.Io.Writer.Allocating = .init(a);
        try chat.render(a, &w.writer, r.chat);
        return w.written();
    }
};

/// Values are walked with recursive functions: nothing real comes near this depth.
fn tooDeep(json: []const u8) bool {
    var depth: u32 = 0;
    var quoted = false;
    var i: usize = 0;
    while (i < json.len) : (i += 1) switch (json[i]) {
        '"' => quoted = !quoted,
        '\\' => i += 1,
        '[', '{' => if (!quoted) {
            depth += 1;
            if (depth > 1000) return true;
        },
        ']', '}' => if (!quoted) {
            depth -|= 1;
        },
        else => {},
    };
    return false;
}

test tooDeep {
    const open: [1001]u8 = @splat('[');
    try std.testing.expect(tooDeep(&open));
    try std.testing.expect(!tooDeep(open[1..]));
    try std.testing.expect(!tooDeep("{\"a\\\"" ++ open ++ "\": 1}"));
}

fn num(comptime T: type, v: ?Value) !?T {
    const x = v orelse return null;
    if (x != .number_string) return error.InvalidNumber;
    if (@typeInfo(T) == .float) return std.fmt.parseFloat(T, x.number_string) catch error.InvalidNumber;
    return std.fmt.parseInt(T, x.number_string, 10) catch error.InvalidNumber;
}

test "what a request says about its tools" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const f = "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":[{\"name\":\"f\"}],";
    const one = try Request.parse(a, f ++ "\"tool_choice\":{\"type\":\"any\",\"disable_parallel_tool_use\":true}}");
    try std.testing.expect(one.choice == .any and one.one_call);
    try std.testing.expect(!(try Request.parse(a, f ++ "\"tool_choice\":{\"type\":\"auto\"}}")).one_call);
    try std.testing.expectError(error.UnknownTool, Request.parse(a, f ++ "\"tool_choice\":{\"type\":\"tool\",\"name\":\"g\"}}"));
    try std.testing.expectError(error.ImpossibleSchema, Request.parse(a, f ++ "\"output_config\":{\"format\":{\"type\":\"json_schema\",\"schema\":{\"anyOf\":[{\"$ref\":\"#\"}]}}}}"));
    const late = try Request.parse(a, "{\"messages\":[{\"role\":\"system\",\"content\":[{\"type\":\"tool_addition\",\"tool\":{\"type\":\"tool_definition\",\"definition\":{\"name\":\"g\"}}}]}]}");
    try std.testing.expect(late.chat.tools.len == 1 and chat.isTrue(get(late.chat.tools[0], "defer_loading")));
}
