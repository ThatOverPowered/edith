//! zig build -Doptimize=ReleaseSafe    -> zig-out/bin/edith (as fast as ReleaseFast, and it stops at a mistake)
//! zig build test                      -> unit tests
const std = @import("std");
const kernels = @import("engine/kernels.zig");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const c_h = b.addTranslateC(.{ .root_source_file = b.path("engine/c.h"), .target = target, .optimize = optimize });
    c_h.addIncludePath(b.path("third_party/Vulkan-Headers/include"));

    const mod = b.createModule(.{ .root_source_file = b.path("engine/main.zig"), .target = target, .optimize = optimize, .link_libc = true, .strip = true });
    mod.addImport("c", c_h.createModule());
    mod.linkSystemLibrary("vulkan", .{});
    for (kernels.list) |k| {
        const cmd = b.addSystemCommand(&.{ "glslc", "--target-env=vulkan1.3", "-O" });
        cmd.addArgs(k.defines);
        cmd.addFileArg(b.path(b.fmt("shaders/{s}.comp", .{k.src})));
        for ([_][]const u8{ "common.glsl", "weights.glsl", "kv.glsl" }) |inc| cmd.addFileInput(b.path(b.fmt("shaders/{s}", .{inc})));
        const spv = cmd.addPrefixedOutputFileArg("-o", b.fmt("{s}.spv", .{k.name}));
        mod.addAnonymousImport(b.fmt("{s}.spv", .{k.name}), .{ .root_source_file = spv });
    }
    const exe = b.addExecutable(.{ .name = "edith", .root_module = mod });
    b.installArtifact(exe);
    const tests = b.addTest(.{ .root_module = mod });
    const run = b.addRunArtifact(tests);
    run.has_side_effects = true; // run again even if nothing changed: a cached result does not say how many passed
    b.step("test", "Unit tests").dependOn(&run.step);
}
