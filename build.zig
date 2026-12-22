//! zig build -Doptimize=ReleaseSafe    -> zig-out/bin/edith-monitor
//! zig build test                      -> unit tests
const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const c_h = b.addTranslateC(.{ .root_source_file = b.path("src/c.h"), .target = target, .optimize = optimize });
    c_h.addSystemIncludePath(.{ .cwd_relative = "/usr/include/freetype2" });
    const mod = b.createModule(.{ .root_source_file = b.path("src/main.zig"), .target = target, .optimize = optimize, .link_libc = true, .strip = true });
    for ([_][]const u8{ "xdg-shell", "xdg-decoration-unstable-v1", "cursor-shape-v1" }) |p| {
        const xml = b.path(b.fmt("protocols/{s}.xml", .{p}));
        const h = b.addSystemCommand(&.{ "wayland-scanner", "client-header" });
        h.addFileArg(xml);
        c_h.addIncludePath(h.addOutputFileArg(b.fmt("{s}.h", .{p})).dirname());
        const code = b.addSystemCommand(&.{ "wayland-scanner", "private-code" });
        code.addFileArg(xml);
        mod.addCSourceFile(.{ .file = code.addOutputFileArg(b.fmt("{s}.c", .{p})) });
    }
    mod.addImport("c", c_h.createModule());
    for ([_][]const u8{ "wayland-client", "freetype" }) |l| mod.linkSystemLibrary(l, .{ .use_pkg_config = .no });
    const exe = b.addExecutable(.{ .name = "edith-monitor", .root_module = mod });
    b.installArtifact(exe);
    const run = b.addRunArtifact(b.addTest(.{ .root_module = mod }));
    run.has_side_effects = true;
    b.step("test", "Unit tests").dependOn(&run.step);
}
