//! A /v1/messages request to a prompt, as Muse's own template writes it, except the date and what a tool_reference loads:
//! in the system block, either would drop the whole prefix cache when it changes.
const std = @import("std");
pub const Value = std.json.Value;
const Writer = std.Io.Writer;

pub const Effort = enum(u32) {
    low = 8,
    medium = 32,
    high = 256,
    xhigh = 512,

    pub fn parse(s: []const u8) Effort {
        if (std.mem.eql(u8, s, "max")) return .xhigh;
        return std.meta.stringToEnum(Effort, s) orelse .high;
    }
};

pub const Error = error{ BadRequest, WriteFailed, OutOfMemory };

/// Field of an object, or null (also for a JSON null or when `v` is not an object).
pub fn get(v: Value, key: []const u8) ?Value {
    if (v != .object) return null;
    const x = v.object.get(key) orelse return null;
    return if (x == .null) null else x;
}

pub fn str(v: ?Value) ?[]const u8 {
    const x = v orelse return null;
    return if (x == .string) x.string else null;
}

pub fn isTrue(v: ?Value) bool {
    const x = v orelse return false;
    return x == .bool and x.bool;
}

pub fn items(v: ?Value) []const Value {
    const x = v orelse return &.{};
    return if (x == .array) x.array.items else &.{};
}

/// JSON as Python's json.dumps(ensure_ascii=False) writes it. Numbers keep the text of the request.
pub fn json(w: *Writer, v: Value) Writer.Error!void {
    switch (v) {
        .null => try w.writeAll("null"),
        .bool => |b| try w.writeAll(if (b) "true" else "false"),
        .integer => |i| try w.print("{d}", .{i}),
        .float => |f| try w.print("{d}", .{f}),
        .number_string => |s| try w.writeAll(s),
        .string => |s| try jsonString(w, s),
        .array => |a| {
            try w.writeByte('[');
            for (a.items, 0..) |x, i| {
                if (i > 0) try w.writeAll(", ");
                try json(w, x);
            }
            try w.writeByte(']');
        },
        .object => |o| {
            try w.writeByte('{');
            for (o.keys(), o.values(), 0..) |k, x, i| {
                if (i > 0) try w.writeAll(", ");
                try jsonString(w, k);
                try w.writeAll(": ");
                try json(w, x);
            }
            try w.writeByte('}');
        },
    }
}

pub fn jsonString(w: *Writer, s: []const u8) Writer.Error!void {
    try w.writeByte('"');
    var done: usize = 0;
    for (s, 0..) |ch, i| {
        const e: []const u8 = switch (ch) {
            '"' => "\\\"",
            '\\' => "\\\\",
            '\n' => "\\n",
            '\r' => "\\r",
            '\t' => "\\t",
            8 => "\\b",
            12 => "\\f",
            0...7, 11, 14...31 => "",
            else => continue,
        };
        try w.writeAll(s[done..i]);
        if (e.len > 0) try w.writeAll(e) else try w.print("\\u{x:0>4}", .{ch});
        done = i + 1;
    }
    try w.writeAll(s[done..]);
    try w.writeByte('"');
}

/// Goes where the text of a request looks like a control token, and the tokenizer drops it. The space Muse's template
/// puts there would break the edits that copy that text. The byte cannot appear in JSON.
pub const mark = 0xFF;

/// Text of the request inside the prompt: nothing in it can become a control token.
pub fn esc(w: *Writer, s: []const u8) Writer.Error!void {
    var i: usize = 0;
    var done: usize = 0;
    while (std.mem.findScalarPos(u8, s, i, '<')) |at| {
        i = at + 1;
        const r = s[i..];
        if (std.mem.startsWith(u8, r, "|") or std.mem.startsWith(u8, r, "image>") or std.mem.startsWith(u8, r, "video>")) {
            try w.writeAll(s[done..i]);
            try w.writeByte(mark);
            done = i;
        }
    }
    try w.writeAll(s[done..]);
}

fn escHeader(w: *Writer, s: []const u8) Writer.Error!void {
    for (s) |ch| {
        try w.writeByte(if (ch == '\r' or ch == '\n') ' ' else ch);
        if (ch == '<') try w.writeByte(mark);
    }
}

pub fn escAttr(w: *Writer, s: []const u8) Writer.Error!void {
    for (s) |ch| switch (ch) {
        '\r', '\n' => try w.writeByte(' '),
        '&' => try w.writeAll("&amp;"),
        '"' => try w.writeAll("&quot;"),
        '\'' => try w.writeAll("&#39;"),
        '<' => try w.writeAll("&lt;"),
        '>' => try w.writeAll("&gt;"),
        else => try w.writeByte(ch),
    };
}

fn escJson(a: std.mem.Allocator, w: *Writer, v: Value) Error!void {
    var t: Writer.Allocating = .init(a);
    try json(&t.writer, v);
    try esc(w, t.written());
}

/// The blocks of a content as text. What Muse cannot read (images, PDF) becomes a notice; what loads a tool, its schema.
fn content(a: std.mem.Allocator, v: ?Value, tools: []const Value, only_text: bool) Error![]const u8 {
    const x = v orelse return "";
    if (x == .string) return x.string;
    var t: Writer.Allocating = .init(a);
    for (items(x)) |b| {
        const ty = str(get(b, "type")) orelse return error.BadRequest;
        const is_text = std.mem.eql(u8, ty, "text");
        const adds = std.mem.eql(u8, ty, "tool_addition");
        const change = adds or std.mem.eql(u8, ty, "tool_removal");
        if (only_text and !is_text and !change and !std.mem.eql(u8, ty, "image") and !std.mem.eql(u8, ty, "document")) continue;
        if (t.written().len > 0) try t.writer.writeAll("\n\n");
        if (is_text) {
            try t.writer.writeAll(str(get(b, "text")) orelse return error.BadRequest);
        } else if (std.mem.eql(u8, ty, "image")) {
            try t.writer.writeAll("[An image was attached here, but this model cannot see images in this session.]");
        } else if (std.mem.eql(u8, ty, "document")) {
            const src = get(b, "source") orelse return error.BadRequest;
            if (std.mem.eql(u8, str(get(src, "type")) orelse "", "text")) {
                try t.writer.writeAll(str(get(src, "data")) orelse "");
            } else try t.writer.writeAll("[A PDF document was attached here, but this model cannot read PDFs directly. Extract its text with a command such as `pdftotext FILE -`.]");
        } else if (change or std.mem.eql(u8, ty, "tool_reference")) {
            const ref = if (change) get(b, "tool") orelse return error.BadRequest else b;
            const name = str(get(get(ref, "definition") orelse ref, if (change) "name" else "tool_name")) orelse return error.BadRequest;
            if (if (change and !adds) null else toolNamed(tools, name)) |tool| {
                try t.writer.writeAll("Loaded tool: ");
                try function(a, &t.writer, tool);
            } else try t.writer.print("The tool {s} is no longer available.", .{name});
        } else if (std.mem.eql(u8, ty, "search_result")) {
            try t.writer.print("{s}\n{s}\n", .{ str(get(b, "title")) orelse "", str(get(b, "source")) orelse "" });
            try t.writer.writeAll(try content(a, get(b, "content"), tools, false));
        } else try json(&t.writer, b);
    }
    return t.written();
}

fn function(a: std.mem.Allocator, w: *Writer, tool: Value) Error!void {
    try w.writeAll("{\"name\": ");
    try json(w, .{ .string = str(get(tool, "name")) orelse return error.BadRequest });
    try w.writeAll(", \"description\": ");
    try json(w, .{ .string = str(get(tool, "description")) orelse "" });
    try w.writeAll(", \"parameters\": ");
    const p = get(tool, "input_schema");
    if (p == null or p.? != .object or p.?.object.count() == 0) {
        try w.writeAll("{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
    } else if (p.?.object.contains("additionalProperties")) {
        try json(w, p.?);
    } else {
        var t: Writer.Allocating = .init(a);
        try json(&t.writer, p.?);
        try w.writeAll(t.written()[0 .. t.written().len - 1]);
        try w.writeAll(", \"additionalProperties\": false}");
    }
    try w.writeByte('}');
}

const tools_intro =
    \\In this environment you have access to a set of tools you can use to answer the user's question.
    \\
    \\You can invoke a function by writing a "<atem:function_calls>" block like the following:
    \\<atem:function_calls>
    \\<atem:invoke name="$FUNCTION_NAME">
    \\<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
    \\...
    \\</atem:invoke>
    \\</atem:function_calls>
    \\
    \\String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
    \\Here are the functions available in JSONSchema format:
    \\// Tool metadata
    \\{"name": "", "description": ""}
    \\// Function schemas
;
const tools_outro =
    \\
    \\
    \\Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
    \\(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)
    \\
    \\to=example_tool_name_1.example_function_name_1
    \\
    \\<atem:function_calls>
    \\<atem:invoke name="example_tool_name_1.example_function_name_1">
    \\<atem:parameter name="example_parameter_1">value_1</atem:parameter>
    \\</atem:invoke>
    \\</atem:function_calls>
    \\
    \\to=example_tool_name_2.example_function_name_2
    \\
    \\<atem:function_calls>
    \\<atem:invoke name="example_tool_name_2.example_function_name_2">
    \\<atem:parameter name="example_parameter_2">This is the value for the second parameter
    \\that can span
    \\"multiple" lines
    \\</atem:parameter>
    \\<atem:parameter name="example_parameter_3">value_3</atem:parameter>
    \\</atem:invoke>
    \\</atem:function_calls>
    \\
    \\Tool Use Constraints:
    \\You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.
    \\
    \\
;

pub const Request = struct {
    system: ?Value = null, // a string or a list of text blocks
    messages: []const Value,
    tools: []const Value = &.{}, // the ones Muse can call; those that load later have defer_loading
    effort: Effort = .high,
    schema: ?Value = null, // of the final text
};

/// The prompt after its <|begin_of_text|>, up to the `<|start|>assistant` the reply goes on from.
pub fn render(a: std.mem.Allocator, w: *Writer, r: Request) Error!void {
    try w.writeAll("<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n");
    var has_strength = false;
    if (r.system) |s| {
        const text = try instructions(a, s);
        if (text.len > 0) {
            try esc(w, text);
            try w.writeAll("\n\n");
            has_strength = std.ascii.findIgnoreCase(text, "reasoning strength:") != null;
        }
    }
    var first: ?[]const u8 = null;
    for (r.tools) |t| {
        if (isTrue(get(t, "defer_loading"))) continue;
        if (first == null) {
            first = str(get(t, "name")) orelse return error.BadRequest;
            try w.writeAll(tools_intro);
        }
        try w.writeByte('\n');
        var f: Writer.Allocating = .init(a);
        try function(a, &f.writer, t);
        try esc(w, f.written());
    }
    if (first != null) try w.writeAll(tools_outro);
    if (r.schema) |s| {
        try w.writeAll("In your final response to the user's latest message the output must adhere to the following json schema: ");
        try escJson(a, w, s);
        try w.writeAll("\n\n");
    }
    if (!has_strength) try w.print("Reasoning strength: {d}.\n\n", .{@intFromEnum(r.effort)});
    try w.writeAll(
        \\Use the appropriate recipient for each message:
        \\
        \\- "self": private reasoning and tool planning.
        \\- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
        \\
    );
    if (first != null) try w.writeAll("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    try w.writeAll(
        \\- "user": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.
        \\
        \\# Valid recipients: "self", "commentary", 
    );
    if (first) |n| {
        try w.writeAll("\"[func_name] (e.g., ");
        try escHeader(w, n);
        try w.writeAll(")\", ");
    }
    try w.writeAll("\"user\".<|eot|>");

    for (r.messages, 0..) |m, i| {
        const role = str(get(m, "role")) orelse return error.BadRequest;
        const c = get(m, "content") orelse return error.BadRequest;
        if (c != .string and c != .array) return error.BadRequest;
        if (std.mem.eql(u8, role, "assistant")) {
            const more = i + 1 < r.messages.len and std.mem.eql(u8, str(get(r.messages[i + 1], "role")) orelse "", "assistant");
            try assistant(a, w, c, more);
        } else if (std.mem.eql(u8, role, "user") or std.mem.eql(u8, role, "system")) {
            for (items(c)) |b| if (std.mem.eql(u8, str(get(b, "type")) orelse return error.BadRequest, "tool_result")) {
                const id = str(get(b, "tool_use_id")) orelse return error.BadRequest;
                const name = toolName(r.messages[0..i], id) orelse return error.BadRequest;
                try w.writeAll("<|start|>tool ");
                try escHeader(w, name);
                try w.writeAll("<|message|><tool_output name=\"");
                try escAttr(w, name);
                try w.writeAll("\">\n");
                try esc(w, try content(a, get(b, "content"), r.tools, false));
                try w.writeAll("\n</tool_output><|eot|>");
            };
            const text = try content(a, c, r.tools, true);
            if (text.len > 0 or c == .string) {
                try w.print("<|start|>{s}<|message|>", .{role});
                try esc(w, text);
                try w.writeAll("<|eot|>");
            }
        } else return error.BadRequest;
    }
    try w.writeAll("<|start|>assistant");
}

/// The system text without Claude Code's attribution line, which changes from one agent to the next.
fn instructions(a: std.mem.Allocator, s: Value) Error![]const u8 {
    var t: Writer.Allocating = .init(a);
    if (s == .string) {
        try t.writer.writeAll(s.string);
    } else for (items(s)) |b| {
        const x = str(get(b, "text")) orelse return error.BadRequest;
        if (std.mem.startsWith(u8, x, "x-anthropic-billing-header")) continue;
        if (t.written().len > 0) try t.writer.writeAll("\n\n");
        try t.writer.writeAll(x);
    }
    var x: []const u8 = t.written();
    for ([_][2][]const u8{ .{ "Reasoning effort", "Reasoning strength" }, .{ "Reasoning Effort", "Reasoning Strength" }, .{ "reasoning effort", "reasoning strength" }, .{ "REASONING EFFORT", "REASONING STRENGTH" } }) |p| {
        x = try std.mem.replaceOwned(u8, a, x, p[0], p[1]);
    }
    return x;
}

/// The messages of a turn, in the order they were written: Muse can reason again after a text or between two calls.
fn assistant(a: std.mem.Allocator, w: *Writer, c: Value, more: bool) Error!void {
    if (c == .string) {
        try w.writeAll("<|start|>assistant to=user<|message|>");
        try esc(w, c.string);
        return w.writeAll("<|eot|>");
    }
    const l = items(c);
    var calls: usize = 0;
    var last: usize = 0; // after it there is nothing to say
    for (l, 1..) |b, i| {
        const ty = str(get(b, "type")) orelse return error.BadRequest;
        calls += @intFromBool(std.mem.eql(u8, ty, "tool_use"));
        if (std.mem.eql(u8, ty, "thinking")) {
            const x = str(get(b, "thinking")) orelse "";
            if (x.len > 0) last = i;
        } else if (!std.mem.eql(u8, ty, "redacted_thinking")) last = i;
    }
    if (last == 0) return w.writeAll("<|start|>assistant to=user<|message|><|eot|>");
    var i: usize = 0;
    while (i < last) {
        const b = l[i];
        const ty = str(get(b, "type")).?;
        if (std.mem.eql(u8, ty, "thinking")) {
            i += 1;
            const x = str(get(b, "thinking")) orelse "";
            if (x.len == 0) continue;
            try w.writeAll("<|start|>assistant to=self<|message|>");
            try esc(w, x);
            try w.writeAll("<|eom|>");
        } else if (std.mem.eql(u8, ty, "tool_use")) {
            i += 1;
            calls -= 1;
            const name = str(get(b, "name")) orelse return error.BadRequest;
            try w.writeAll("<|start|>assistant to=");
            try escHeader(w, name);
            try w.writeAll("<|message|><atem:function_calls>\n<atem:invoke name=\"");
            try escAttr(w, name);
            try w.writeAll("\">\n");
            const in = get(b, "input") orelse return error.BadRequest;
            if (in != .object) return error.BadRequest;
            for (in.object.keys(), in.object.values()) |k, v| {
                try w.writeAll("<atem:parameter name=\"");
                try escAttr(w, k);
                try w.writeAll("\">");
                if (v == .string) try esc(w, v.string) else try escJson(a, w, v);
                try w.writeAll("</atem:parameter>\n");
            }
            try w.writeAll("</atem:invoke>\n</atem:function_calls>");
            try w.writeAll(if (i < last or more) "<|eom|>" else "<|eot|>");
        } else {
            // the texts that come together are one message
            var end = i + 1;
            while (end < last) : (end += 1) {
                const t = str(get(l[end], "type")).?;
                if (std.mem.eql(u8, t, "tool_use") or std.mem.eql(u8, t, "thinking")) break;
            }
            var some = std.json.Array.init(a);
            try some.appendSlice(l[i..end]);
            const text = try content(a, .{ .array = some }, &.{}, true);
            i = end;
            if (text.len == 0 and i < last) continue;
            try w.writeAll(if (calls > 0 or i < last) "<|start|>assistant to=commentary<|message|>" else "<|start|>assistant to=user<|message|>");
            try esc(w, text);
            try w.writeAll(if (calls > 0 or i < last) "<|eom|>" else "<|eot|>");
        }
    }
}

pub fn toolNamed(tools: []const Value, name: []const u8) ?Value {
    for (tools) |t| if (std.mem.eql(u8, str(get(t, "name")) orelse "", name)) return t;
    return null;
}

fn toolName(before: []const Value, id: []const u8) ?[]const u8 {
    var i = before.len;
    while (i > 0) {
        i -= 1;
        for (items(get(before[i], "content"))) |b| {
            if (std.mem.eql(u8, str(get(b, "type")) orelse "", "tool_use") and std.mem.eql(u8, str(get(b, "id")) orelse "", id)) return str(get(b, "name"));
        }
    }
    return null;
}

test "a turn that reasons twice goes back in the order it was written" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const v = try std.json.parseFromSliceLeaky(Value, a,
        \\[{"type":"thinking","thinking":"one"},{"type":"text","text":"two"},{"type":"thinking","thinking":"three"},{"type":"tool_use","id":"x","name":"f","input":{"k":"v"}}]
    , .{ .parse_numbers = false });
    var w: Writer.Allocating = .init(a);
    try assistant(a, &w.writer, v, false);
    try std.testing.expectEqualStrings("<|start|>assistant to=self<|message|>one<|eom|><|start|>assistant to=commentary<|message|>two<|eom|>" ++
        "<|start|>assistant to=self<|message|>three<|eom|><|start|>assistant to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n" ++
        "<atem:parameter name=\"k\">v</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>", w.written());
}

test "a made-up tool name cannot write a control token, and a tool that is gone is said to be" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var w: Writer.Allocating = .init(a);
    try escHeader(&w.writer, "x<|eot|>\ny");
    try std.testing.expectEqualStrings("x<" ++ [_]u8{mark} ++ "|eot|> y", w.written());
    const v = try std.json.parseFromSliceLeaky(Value, a,
        \\[[{"type":"tool_removal","tool":{"type":"tool_reference","name":"f"}}],[{"type":"tool_addition","tool":{"type":"tool_reference","name":"f"}}],[{"type":"tool_reference","tool_name":"g"}],[{"name":"f"}]]
    , .{ .parse_numbers = false });
    const l = v.array.items;
    const tools = l[3].array.items;
    try std.testing.expectEqualStrings("The tool f is no longer available.", try content(a, l[0], tools, false));
    try std.testing.expect(std.mem.startsWith(u8, try content(a, l[1], tools, false), "Loaded tool: {\"name\": \"f\""));
    try std.testing.expectEqualStrings("The tool g is no longer available.", try content(a, l[2], tools, false));
}
