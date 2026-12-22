//! The words of the window: English, or Spanish where the system is in Spanish. Each text is written once per language,
//! next to where it is shown.
const std = @import("std");
const c = @import("c");

pub var spanish = false;

/// As gettext does: the first of these variables that says something.
pub fn detect() void {
    for ([_][*:0]const u8{ "LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG" }) |k| {
        const v = std.mem.span(c.getenv(k) orelse continue);
        if (v.len == 0) continue;
        spanish = std.mem.startsWith(u8, v, "es") and (v.len == 2 or !std.ascii.isAlphabetic(v[2]));
        return;
    }
}

pub fn tr(en: []const u8, es: []const u8) []const u8 {
    return if (spanish) es else en;
}

/// Two formats for the same arguments.
pub fn fmt(a: std.mem.Allocator, comptime en: []const u8, comptime es: []const u8, args: anytype) []const u8 {
    return (if (spanish) std.fmt.allocPrint(a, es, args) else std.fmt.allocPrint(a, en, args)) catch "";
}

test "the language is the system's, and English for the ones there is no text in" {
    defer spanish = false;
    const keys = [_][*:0]const u8{ "LANGUAGE", "LC_ALL", "LC_MESSAGES", "LANG" };
    for ([_]struct { [4][*:0]const u8, bool }{
        .{ .{ "", "", "", "" }, false },             .{ .{ "", "", "", "es_ES.UTF-8" }, true },   .{ .{ "", "", "", "es" }, true },
        .{ .{ "", "", "", "est_EE.UTF-8" }, false }, .{ .{ "", "C", "", "es_ES.UTF-8" }, false }, .{ .{ "es:en", "", "", "en_US.UTF-8" }, true },
    }) |x| {
        spanish = !x[1];
        for (keys, x[0]) |k, v| _ = c.setenv(k, v, 1);
        if (x[0][3][0] == 0) spanish = false; // nothing said: it stays as it was, English
        detect();
        try std.testing.expectEqual(x[1], spanish);
    }
}
