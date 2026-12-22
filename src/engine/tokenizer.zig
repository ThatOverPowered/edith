//! Muse's byte-level BPE. Text is cut into words with the o200k rule, a word that is a token stays whole, and the rest
//! goes through the merges (lowest rank first, leftmost on ties), as llama.cpp does for `inkling2`.
const std = @import("std");
const gguf = @import("gguf.zig");
const udata = @import("unicode_data.zig");

pub const begin_of_text = 200000;
pub const end_of_text = 200001;
pub const eom = 200007;
pub const eot = 200008;
pub const start = 200022;
pub const message = 200023;

const number = 0x0002;
const letter = 0x0004;
const mark = 0x0010;
const space = 0x0100;
const lower = 0x0200;
const upper = 0x0400;
const title = 0x1000;

fn slowFlags(cpt: u32) u16 {
    if (cpt >= 0x110000) return 0;
    var lo: usize = 0;
    var hi: usize = udata.ranges.len;
    while (hi - lo > 1) {
        const mid = (lo + hi) / 2;
        if (udata.ranges[mid][0] <= cpt) lo = mid else hi = mid;
    }
    var f: u16 = @intCast(udata.ranges[lo][1]);
    for (udata.whitespace) |w| if (w == cpt) {
        f |= space;
    };
    return f;
}

/// [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
fn isU(f: u16) bool {
    return f & (letter | mark) != 0 and f & lower == 0;
}
/// [\p{Ll}\p{Lm}\p{Lo}\p{M}]
fn isL(f: u16) bool {
    return f & (letter | mark) != 0 and f & (upper | title) == 0;
}

/// A text as codepoints: their flags, and where each one starts in the bytes.
const Text = struct {
    cpts: []const u32,
    flags: []const u16,

    fn cpt(t: Text, i: usize) u32 {
        return if (i < t.cpts.len) t.cpts[i] else std.math.maxInt(u32);
    }
    fn fl(t: Text, i: usize) u16 {
        return if (i < t.flags.len) t.flags[i] else 0;
    }

    /// The end of the letters from i, or i: U*L+ first, giving back what both classes share, and then U+.
    fn letters(t: Text, i: usize) usize {
        var u = i;
        while (isU(t.fl(u))) u += 1;
        var e = u;
        while (isL(t.fl(e))) e += 1;
        if (e > u) return e;
        while (e > i) : (e -= 1) if (isL(t.fl(e - 1))) return e;
        return i;
    }

    /// (?i:'s|'t|'re|'ve|'m|'ll|'d)?
    fn contraction(t: Text, i: usize) usize {
        if (t.cpt(i) != '\'') return i;
        const a = fold(t.cpt(i + 1));
        const b = fold(t.cpt(i + 2));
        if (a == 's' or a == 't' or a == 'm' or a == 'd') return i + 2;
        if ((a == 'r' and b == 'e') or (a == 'v' and b == 'e') or (a == 'l' and b == 'l')) return i + 3;
        return i;
    }

    fn fold(c: u32) u32 {
        if (c == 0x017F) return 's';
        return if (c >= 'A' and c <= 'Z') c + 32 else c;
    }

    /// End of the word that starts at i:
    /// [^\r\n\p{L}\p{N}]?U*L+(contraction)? | [^\r\n\p{L}\p{N}]?U+L*(contraction)? | \p{N}{1,3} |
    /// " "?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
    fn next(t: Text, i: usize) usize {
        const c0 = t.cpts[i];
        const f0 = t.flags[i];
        const prefix = c0 != '\r' and c0 != '\n' and f0 & (letter | number) == 0;
        // the first alternative, with and without the prefix, goes before the second
        for ([_]bool{ true, false }) |need_lower| for ([_]bool{ true, false }) |with| {
            if (with and !prefix) continue;
            const s = i + @intFromBool(with);
            const e = t.letters(s);
            if (e == s) {
                if (need_lower) continue;
                var u = s;
                while (isU(t.fl(u))) u += 1;
                if (u > s) return t.contraction(u);
                continue;
            }
            return t.contraction(e);
        };
        if (f0 & number != 0) {
            var e = i + 1;
            while (e < i + 3 and t.fl(e) & number != 0) e += 1;
            return e;
        }
        const other = struct {
            fn f(x: Text, k: usize) bool {
                return k < x.cpts.len and x.flags[k] & (space | letter | number) == 0;
            }
        }.f;
        const s = i + @intFromBool(c0 == ' ');
        if (other(t, s)) {
            var e = s;
            while (other(t, e)) e += 1;
            while (t.cpt(e) == '\r' or t.cpt(e) == '\n' or t.cpt(e) == '/') e += 1;
            return e;
        }
        var e = i;
        var newline: usize = 0;
        while (t.fl(e) & space != 0) : (e += 1) if (t.cpts[e] == '\r' or t.cpts[e] == '\n') {
            newline = e + 1;
        };
        if (newline > 0) return newline;
        if (e > i + 1 and e < t.cpts.len) return e - 1;
        return @max(e, i + 1);
    }
};

const Merge = struct { rank: u32, result: u32 };

pub const Tokenizer = struct {
    arena: std.heap.ArenaAllocator,
    pieces: [][]const u8, // the bytes of each token (its name, for the special ones)
    special: []bool,
    ids: std.StringHashMapUnmanaged(u32) = .empty, // of the normal tokens, by their bytes
    special_ids: std.StringHashMapUnmanaged(u32) = .empty,
    merges: std.AutoHashMapUnmanaged(u64, Merge) = .empty,
    byte_tok: [256]u32 = undefined,
    flags: []u16, // of the codepoints below 0x10000

    pub fn init(gpa: std.mem.Allocator, f: *const gguf.File) !Tokenizer {
        if (!std.mem.eql(u8, try f.str("tokenizer.ggml.pre"), "inkling2")) return error.UnknownPreTokenizer;
        var t = Tokenizer{ .arena = .init(gpa), .pieces = undefined, .special = undefined, .flags = undefined };
        errdefer t.arena.deinit();
        const a = t.arena.allocator();
        t.flags = try a.alloc(u16, 0x10000);
        for (t.flags, 0..) |*x, i| x.* = slowFlags(@intCast(i));

        // bytes_to_unicode of GPT-2, undone: the byte each codepoint of a token stands for
        var byte_of: [512]u8 = undefined;
        var n: u32 = 0;
        var cpt_of: [256]u32 = undefined;
        for (0..256) |b| {
            const plain = (b >= 0x21 and b <= 0x7E) or (b >= 0xA1 and b <= 0xAC) or (b >= 0xAE);
            cpt_of[b] = if (plain) @intCast(b) else 256 + n;
            if (!plain) n += 1;
            byte_of[cpt_of[b]] = @intCast(b);
        }

        var toks = try f.array("tokenizer.ggml.tokens");
        var types = try f.array("tokenizer.ggml.token_type");
        if (types.etype != .i32 or types.len != toks.len) return error.WrongMetadataType;
        t.pieces = try a.alloc([]const u8, @intCast(toks.len));
        t.special = try a.alloc(bool, t.pieces.len);
        try t.ids.ensureTotalCapacity(a, @intCast(toks.len));
        for (t.pieces, t.special, 0..) |*p, *sp, i| {
            const text = try toks.r.str();
            sp.* = try types.r.int(i32) != 1;
            if (sp.*) {
                p.* = text;
                try t.special_ids.put(a, text, @intCast(i));
                continue;
            }
            const raw = try a.alloc(u8, text.len);
            var k: usize = 0;
            var it = (try std.unicode.Utf8View.init(text)).iterator();
            while (it.nextCodepoint()) |cp| : (k += 1) raw[k] = byte_of[cp];
            p.* = raw[0..k];
            t.ids.putAssumeCapacity(p.*, @intCast(i));
        }
        for (0..256) |b| t.byte_tok[b] = t.ids.get(&.{@intCast(b)}) orelse return error.MissingByteToken;

        var ms = try f.array("tokenizer.ggml.merges");
        try t.merges.ensureTotalCapacity(a, @intCast(ms.len));
        var buf: [1024]u8 = undefined;
        for (0..@intCast(ms.len)) |rank| {
            const m = try ms.r.str();
            var k: usize = 0;
            var cut: usize = 0;
            var it = (try std.unicode.Utf8View.init(m)).iterator();
            while (it.nextCodepoint()) |cp| {
                if (cp == ' ') {
                    cut = k;
                } else {
                    buf[k] = byte_of[cp];
                    k += 1;
                }
            }
            const l = t.ids.get(buf[0..cut]) orelse return error.MergeOutsideVocabulary;
            const r = t.ids.get(buf[cut..k]) orelse return error.MergeOutsideVocabulary;
            const res = t.ids.get(buf[0..k]) orelse return error.MergeOutsideVocabulary;
            const g = t.merges.getOrPutAssumeCapacity(@as(u64, l) << 32 | r);
            if (!g.found_existing) g.value_ptr.* = .{ .rank = @intCast(rank), .result = res };
        }
        return t;
    }

    pub fn deinit(t: *Tokenizer) void {
        t.arena.deinit();
    }

    /// Appends the ids of `text`. With `special`, the control tokens written in it (<|...|>) count as such.
    pub fn encode(t: *const Tokenizer, gpa: std.mem.Allocator, text: []const u8, special: bool, out: *std.ArrayList(u32)) !void {
        var done: usize = 0;
        var from: usize = 0;
        if (special) while (std.mem.indexOfPos(u8, text, from, "<|")) |at| {
            const end = std.mem.indexOfPos(u8, text, at + 2, "|>") orelse break;
            from = at + 2;
            const id = t.special_ids.get(text[at .. end + 2]) orelse continue;
            try t.words(gpa, text[done..at], out);
            try out.append(gpa, id);
            done = end + 2;
            from = done;
        };
        try t.words(gpa, text[done..], out);
    }

    fn words(t: *const Tokenizer, gpa: std.mem.Allocator, marked: []const u8, out: *std.ArrayList(u32)) !void {
        if (marked.len == 0) return;
        // chat.zig marks the "<|" of other people's text so that it is not read as a control token
        var clean: ?[]u8 = null;
        defer if (clean) |x| gpa.free(x);
        const text = if (std.mem.findScalar(u8, marked, 0xFF) == null) marked else blk: {
            clean = try gpa.alloc(u8, marked.len);
            var k: usize = 0;
            for (marked) |b| if (b != 0xFF) {
                clean.?[k] = b;
                k += 1;
            };
            break :blk clean.?[0..k];
        };
        const cpts = try gpa.alloc(u32, text.len);
        defer gpa.free(cpts);
        const flags = try gpa.alloc(u16, text.len);
        defer gpa.free(flags);
        const at = try gpa.alloc(u32, text.len + 1);
        defer gpa.free(at);
        var n: usize = 0;
        var i: usize = 0;
        while (i < text.len) : (n += 1) {
            at[n] = @intCast(i);
            const len = std.unicode.utf8ByteSequenceLength(text[i]) catch return error.InvalidUtf8;
            if (i + len > text.len) return error.InvalidUtf8;
            cpts[n] = if (len == 1) text[i] else std.unicode.utf8Decode(text[i..][0..len]) catch return error.InvalidUtf8;
            flags[n] = if (cpts[n] < 0x10000) t.flags[cpts[n]] else slowFlags(cpts[n]);
            i += len;
        }
        at[n] = @intCast(text.len);
        const x = Text{ .cpts = cpts[0..n], .flags = flags[0..n] };
        var w: usize = 0;
        while (w < n) {
            const e = x.next(w);
            try t.bpe(gpa, text[at[w]..at[e]], out);
            w = e;
        }
    }

    const Sym = struct { id: u32, prev: u32, next: u32 };
    const none = std.math.maxInt(u32);
    const Pair = struct { rank: u32, left: u32, lid: u32, rid: u32, result: u32 };

    fn order(_: void, a: Pair, b: Pair) std.math.Order {
        return if (a.rank != b.rank) std.math.order(a.rank, b.rank) else std.math.order(a.left, b.left);
    }

    fn bpe(t: *const Tokenizer, gpa: std.mem.Allocator, word: []const u8, out: *std.ArrayList(u32)) !void {
        if (t.ids.get(word)) |id| return out.append(gpa, id);
        const syms = try gpa.alloc(Sym, word.len);
        defer gpa.free(syms);
        for (syms, word, 0..) |*s, b, i| s.* = .{ .id = t.byte_tok[b], .prev = if (i == 0) none else @intCast(i - 1), .next = if (i + 1 == word.len) none else @intCast(i + 1) };
        var q: std.PriorityQueue(Pair, void, order) = .empty;
        defer q.deinit(gpa);
        const push = struct {
            fn f(tk: *const Tokenizer, g: std.mem.Allocator, qq: anytype, ss: []const Sym, l: u32) !void {
                if (l == none or ss[l].next == none) return;
                const r = ss[l].next;
                const m = tk.merges.get(@as(u64, ss[l].id) << 32 | ss[r].id) orelse return;
                try qq.push(g, .{ .rank = m.rank, .left = l, .lid = ss[l].id, .rid = ss[r].id, .result = m.result });
            }
        }.f;
        for (0..word.len) |i| try push(t, gpa, &q, syms, @intCast(i));
        while (q.pop()) |p| {
            const l = &syms[p.left];
            if (l.id != p.lid or l.next == none or syms[l.next].id != p.rid) continue;
            const r = &syms[l.next];
            l.id = p.result;
            l.next = r.next;
            r.id = none; // gone
            if (l.next != none) syms[l.next].prev = p.left;
            try push(t, gpa, &q, syms, l.prev);
            try push(t, gpa, &q, syms, p.left);
        }
        var i: u32 = 0;
        while (i != none) : (i = syms[i].next) try out.append(gpa, syms[i].id);
    }
};

test "words" {
    const gpa = std.testing.allocator;
    const cases = [_]struct { []const u8, []const usize }{
        .{ "Hello world's 12345  \n\nfoo!!/\n", &.{ 5, 8, 1, 3, 2, 4, 3, 4 } },
        .{ "camelCaseHTTP a  b", &.{ 5, 4, 4, 2, 1, 2 } },
    };
    for (cases) |cs| {
        const cpts = try gpa.alloc(u32, cs[0].len);
        defer gpa.free(cpts);
        const flags = try gpa.alloc(u16, cs[0].len);
        defer gpa.free(flags);
        for (cs[0], cpts, flags) |b, *x, *f| {
            x.* = b;
            f.* = slowFlags(b);
        }
        const t = Text{ .cpts = cpts, .flags = flags };
        var at: usize = 0;
        for (cs[1]) |n| {
            try std.testing.expectEqual(at + n, t.next(at));
            at += n;
        }
        try std.testing.expectEqual(cs[0].len, at);
    }
}
