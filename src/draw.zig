//! Drawing on the CPU: rectangles and text into a buffer of 0xRRGGBB pixels. The GPU has no part in it, because the
//! video memory is what Edith needs most.
const std = @import("std");
const c = @import("c");

pub const Canvas = struct {
    px: []u32,
    w: i32,
    h: i32,

    pub fn rect(s: Canvas, x: i32, y: i32, w: i32, h: i32, color: u32) void {
        const x0, const x1 = .{ std.math.clamp(x, 0, s.w), std.math.clamp(x + w, 0, s.w) };
        if (x1 <= x0) return;
        var j = @max(y, 0);
        while (j < @min(y + h, s.h)) : (j += 1) @memset(s.px[@intCast(j * s.w + x0)..@intCast(j * s.w + x1)], color);
    }

    /// Draws `str` with its baseline at `y` and returns where it ends.
    pub fn text(s: Canvas, f: *Font, x: i32, y: i32, str: []const u8, color: u32) i32 {
        var at = x;
        var it = std.unicode.Utf8View.initUnchecked(str).iterator();
        while (it.nextCodepoint()) |u| {
            const g = f.glyph(u);
            for (0..g.h) |j| for (0..g.w) |i| {
                const px, const py = .{ at + g.left + @as(i32, @intCast(i)), y - g.top + @as(i32, @intCast(j)) };
                if (px < 0 or py < 0 or px >= s.w or py >= s.h) continue;
                const p = &s.px[@intCast(py * s.w + px)];
                p.* = mix(p.*, color, g.cover[j * g.w + i]);
            };
            at += g.advance;
        }
        return at;
    }

    /// The same, ending at `x`.
    pub fn textRight(s: Canvas, f: *Font, x: i32, y: i32, str: []const u8, color: u32) void {
        _ = s.text(f, x - f.width(str), y, str, color);
    }
};

fn mix(a: u32, b: u32, t: u32) u32 {
    var out: u32 = 0;
    inline for (.{ 0, 8, 16 }) |sh| out |= (((a >> sh & 255) * (255 - t) + (b >> sh & 255) * t + 127) / 255) << sh;
    return out;
}

const Glyph = struct { w: u32, h: u32, left: i32, top: i32, advance: i32, cover: []const u8 };

pub const Font = struct {
    gpa: std.mem.Allocator,
    ft: c.FT_Library,
    size: u32,
    faces: [4]c.FT_Face = @splat(null), // the first one, and the ones that had what it lacks
    cache: std.AutoHashMapUnmanaged(u21, Glyph) = .empty,

    /// `pattern`: what fontconfig understands, such as "sans:medium".
    pub fn open(gpa: std.mem.Allocator, ft: c.FT_Library, comptime pattern: [:0]const u8, size: u32) !Font {
        var f: Font = .{ .gpa = gpa, .ft = ft, .size = size };
        f.faces[0] = f.find(pattern) orelse return error.NoFont;
        return f;
    }

    /// Asks the command of fontconfig, so that the library and its index do not stay in memory.
    fn find(f: *const Font, pattern: []const u8) c.FT_Face {
        var buf: [128]u8 = undefined;
        const p = c.popen((std.fmt.bufPrintSentinel(&buf, "fc-match -f '%{{index}} %{{file}}' {s}", .{pattern}, 0) catch return null).ptr, "r") orelse return null;
        defer _ = c.pclose(p);
        var out: [1024]u8 = undefined;
        const n = c.fread(&out, 1, out.len - 1, p);
        out[n] = 0;
        const space = std.mem.findScalar(u8, out[0..n], ' ') orelse return null;
        const index = std.fmt.parseInt(c_long, out[0..space], 10) catch return null;
        var face: c.FT_Face = undefined;
        if (c.FT_New_Face(f.ft, out[space + 1 ..].ptr, index, &face) != 0) return null;
        if (c.FT_Set_Pixel_Sizes(face, 0, f.size) == 0) return face;
        _ = c.FT_Done_Face(face); // pictures in colour, which is what emoji are
        return null;
    }

    fn faceWith(f: *Font, u: u21) c.FT_Face {
        for (&f.faces) |*face| {
            if (face.* == null) {
                var buf: [32]u8 = undefined;
                face.* = f.find(std.fmt.bufPrint(&buf, "sans:charset={x}", .{u}) catch unreachable) orelse return null;
            }
            if (c.FT_Get_Char_Index(face.*, u) != 0) return face.*;
        }
        return null;
    }

    /// What no font has takes no room, and is looked for only once.
    fn glyph(f: *Font, u: u21) Glyph {
        if (f.cache.get(u)) |g| return g;
        const g = f.draw(u) orelse Glyph{ .w = 0, .h = 0, .left = 0, .top = 0, .advance = 0, .cover = "" };
        f.cache.put(f.gpa, u, g) catch {};
        return g;
    }

    fn draw(f: *Font, u: u21) ?Glyph {
        const face = f.faceWith(u) orelse return null;
        if (c.FT_Load_Char(face, u, c.FT_LOAD_RENDER | c.FT_LOAD_TARGET_LIGHT) != 0) return null;
        const s = face.*.glyph.*;
        const cover = f.gpa.alloc(u8, s.bitmap.width * s.bitmap.rows) catch return null;
        for (0..s.bitmap.rows) |j| @memcpy(cover[j * s.bitmap.width ..][0..s.bitmap.width], s.bitmap.buffer[j * @as(usize, @intCast(s.bitmap.pitch)) ..]);
        return .{ .w = s.bitmap.width, .h = s.bitmap.rows, .left = s.bitmap_left, .top = s.bitmap_top, .advance = @intCast(s.advance.x >> 6), .cover = cover };
    }

    pub fn width(f: *Font, str: []const u8) i32 {
        var w: i32 = 0;
        var it = std.unicode.Utf8View.initUnchecked(str).iterator();
        while (it.nextCodepoint()) |u| w += f.glyph(u).advance;
        return w;
    }
};

test "letters the font lacks come from another one, or take no room" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var ft: c.FT_Library = undefined;
    try std.testing.expectEqual(0, c.FT_Init_FreeType(&ft));
    var f: Font = try .open(arena.allocator(), ft, "sans", 14);
    try std.testing.expect(f.width("Abc") > 0);
    try std.testing.expectEqual(0, f.width("\u{10fffe}\u{10fffe}"));
    if (f.faceWith('修')) |face| {
        try std.testing.expect(c.FT_Get_Char_Index(face, '修') != 0);
        try std.testing.expect(f.width("修") >= 10);
    }
    try std.testing.expectEqual(f.width("Abc"), f.width("Abc🚀")); // no emoji in one colour here
}
