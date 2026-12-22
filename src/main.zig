//! edith-monitor [PORT]: a small window with what Edith is doing, how fast, and how busy the computer is.
//! It reads and draws once a second, sends a frame only if something changed, and sleeps while nobody can see it.
const std = @import("std");
const c = @import("c");
const data = @import("data.zig");
const draw = @import("draw.zig");
const lang = @import("lang.zig");
const view = @import("view.zig");

const Buffer = struct { wl: ?*c.wl_buffer = null, px: []u32 = &.{}, busy: bool = false };

/// The window. The compositor's events land here.
const W = struct {
    var comp: ?*c.wl_compositor = null;
    var shm: ?*c.wl_shm = null;
    var base: ?*c.xdg_wm_base = null;
    var seat: ?*c.wl_seat = null;
    var deco: ?*c.zxdg_decoration_manager_v1 = null;
    var cursors: ?*c.wp_cursor_shape_manager_v1 = null;
    var keyboard: ?*c.wl_keyboard = null;
    var pointer: ?*c.wl_pointer = null;
    var surface: ?*c.wl_surface = null;
    var fonts: *view.Fonts = undefined;
    var page: view.Page = .summary;
    var w: i32 = view.size[0];
    var h: i32 = view.size[1];
    var focus = false;
    var shift = false;
    var hot: ?view.Page = null; // the tab under the pointer
    var tabs = false; // there are some
    var asked: [2]i32 = .{ 0, 0 };
    var hidden = false;
    var open = true;
    var ready = false; // configured: it can be drawn
    var dirty = true; // draw now, without waiting for the next second
    var map: []align(4096) u8 = &.{};
    var bufs: [2]Buffer = .{ .{}, .{} };
    var front: usize = 0;

    fn global(_: ?*anyopaque, r: ?*c.wl_registry, id: u32, iface: [*c]const u8, ver: u32) callconv(.c) void {
        inline for (.{ .{ &comp, "wl_compositor", 4 }, .{ &shm, "wl_shm", 1 }, .{ &base, "xdg_wm_base", 6 }, .{ &seat, "wl_seat", 1 }, .{ &deco, "zxdg_decoration_manager_v1", 1 }, .{ &cursors, "wp_cursor_shape_manager_v1", 1 } }) |x|
            if (std.mem.eql(u8, std.mem.span(iface), x[1])) {
                x[0].* = @ptrCast(c.wl_registry_bind(r, id, &@field(c, x[1] ++ "_interface"), @min(ver, x[2])));
            };
    }
    fn globalGone(_: ?*anyopaque, _: ?*c.wl_registry, _: u32) callconv(.c) void {}
    const registry_l: c.wl_registry_listener = .{ .global = global, .global_remove = globalGone };

    fn ping(_: ?*anyopaque, b: ?*c.xdg_wm_base, serial: u32) callconv(.c) void {
        c.xdg_wm_base_pong(b, serial);
    }
    const base_l: c.xdg_wm_base_listener = .{ .ping = ping };

    fn configure(_: ?*anyopaque, s: ?*c.xdg_surface, serial: u32) callconv(.c) void {
        c.xdg_surface_ack_configure(s, serial);
        if (asked[0] > 0 and asked[1] > 0) w, h = asked;
        ready = true;
        dirty = true;
    }
    const surface_l: c.xdg_surface_listener = .{ .configure = configure };

    fn topConfigure(_: ?*anyopaque, _: ?*c.xdg_toplevel, nw: i32, nh: i32, states: [*c]c.wl_array) callconv(.c) void {
        asked = .{ nw, nh };
        const list = @as([*c]const u32, @ptrCast(@alignCast(states.*.data)))[0 .. states.*.size / 4];
        hidden = std.mem.findScalar(u32, list, c.XDG_TOPLEVEL_STATE_SUSPENDED) != null;
    }
    fn topClose(_: ?*anyopaque, _: ?*c.xdg_toplevel) callconv(.c) void {
        open = false;
    }
    fn topBounds(_: ?*anyopaque, _: ?*c.xdg_toplevel, _: i32, _: i32) callconv(.c) void {}
    fn topCaps(_: ?*anyopaque, _: ?*c.xdg_toplevel, _: [*c]c.wl_array) callconv(.c) void {}
    const top_l: c.xdg_toplevel_listener = .{ .configure = topConfigure, .close = topClose, .configure_bounds = topBounds, .wm_capabilities = topCaps };

    fn show(p: view.Page) void {
        page = p;
        dirty = true;
    }

    fn seatCaps(_: ?*anyopaque, s: ?*c.wl_seat, caps: u32) callconv(.c) void {
        if (caps & c.WL_SEAT_CAPABILITY_KEYBOARD != 0 and keyboard == null) {
            keyboard = c.wl_seat_get_keyboard(s);
            _ = c.wl_keyboard_add_listener(keyboard, &key_l, null);
        }
        if (caps & c.WL_SEAT_CAPABILITY_POINTER != 0 and pointer == null) {
            pointer = c.wl_seat_get_pointer(s);
            _ = c.wl_pointer_add_listener(pointer, &pointer_l, null);
        }
    }
    const seat_l: c.wl_seat_listener = .{ .capabilities = seatCaps };

    fn keymap(_: ?*anyopaque, _: ?*c.wl_keyboard, _: u32, fd: i32, _: u32) callconv(.c) void {
        _ = c.close(fd);
    }
    fn enter(_: ?*anyopaque, _: ?*c.wl_keyboard, _: u32, _: ?*c.wl_surface, _: [*c]c.wl_array) callconv(.c) void {
        focus = true;
        dirty = true;
    }
    fn leave(_: ?*anyopaque, _: ?*c.wl_keyboard, _: u32, _: ?*c.wl_surface) callconv(.c) void {
        focus = false;
        shift = false; // its release goes to another window
        dirty = true;
    }
    fn key(_: ?*anyopaque, _: ?*c.wl_keyboard, _: u32, _: u32, code: u32, state: u32) callconv(.c) void {
        const down = state == c.WL_KEYBOARD_KEY_STATE_PRESSED;
        if (code == c.KEY_LEFTSHIFT or code == c.KEY_RIGHTSHIFT) shift = down;
        if (!down) return;
        switch (code) { // by position, so q is where a QWERTY has it
            c.KEY_ESC, c.KEY_Q => open = false,
            c.KEY_TAB => show(page.turn(if (shift) -1 else 1)),
            c.KEY_SPACE, c.KEY_ENTER, c.KEY_RIGHT => show(page.turn(1)),
            c.KEY_LEFT => show(page.turn(-1)),
            else => {},
        }
    }
    fn mods(_: ?*anyopaque, _: ?*c.wl_keyboard, _: u32, _: u32, _: u32, _: u32, _: u32) callconv(.c) void {}
    const key_l: c.wl_keyboard_listener = .{ .keymap = keymap, .enter = enter, .leave = leave, .key = key, .modifiers = mods };

    fn pointerEnter(_: ?*anyopaque, q: ?*c.wl_pointer, serial: u32, _: ?*c.wl_surface, x: c.wl_fixed_t, y: c.wl_fixed_t) callconv(.c) void {
        entered = serial;
        shape = 0;
        motion(null, q, 0, x, y);
    }
    fn pointerLeave(_: ?*anyopaque, _: ?*c.wl_pointer, _: u32, _: ?*c.wl_surface) callconv(.c) void {
        dirty = dirty or hot != null;
        hot = null;
    }
    fn motion(_: ?*anyopaque, q: ?*c.wl_pointer, _: u32, fx: c.wl_fixed_t, fy: c.wl_fixed_t) callconv(.c) void {
        const on = if (tabs) view.tab(fonts, h, fx >> 8, fy >> 8) else null; // 24.8 fixed point
        dirty = dirty or on != hot;
        hot = on;
        const want: u32 = if (on != null) c.WP_CURSOR_SHAPE_DEVICE_V1_SHAPE_POINTER else c.WP_CURSOR_SHAPE_DEVICE_V1_SHAPE_DEFAULT;
        if (want == shape) return;
        shape = want;
        const dev = c.wp_cursor_shape_manager_v1_get_pointer(cursors orelse return, q);
        c.wp_cursor_shape_device_v1_set_shape(dev, entered, want);
        c.wp_cursor_shape_device_v1_destroy(dev);
    }
    var entered: u32 = 0;
    var shape: u32 = 0;
    fn click(_: ?*anyopaque, _: ?*c.wl_pointer, _: u32, _: u32, code: u32, state: u32) callconv(.c) void {
        if (code == c.BTN_LEFT and state == c.WL_POINTER_BUTTON_STATE_PRESSED) show(hot orelse return);
    }
    fn axis(_: ?*anyopaque, _: ?*c.wl_pointer, _: u32, _: u32, _: c.wl_fixed_t) callconv(.c) void {}
    const pointer_l: c.wl_pointer_listener = .{ .enter = pointerEnter, .leave = pointerLeave, .motion = motion, .button = click, .axis = axis };

    fn release(p: ?*anyopaque, _: ?*c.wl_buffer) callconv(.c) void {
        @as(*Buffer, @ptrCast(@alignCast(p))).busy = false;
    }
    const buffer_l: c.wl_buffer_listener = .{ .release = release };

    /// Two buffers of the window's size, in memory shared with the compositor.
    fn resize() !void {
        const n: usize = @intCast(w * h);
        if (bufs[0].px.len == n and map.len > 0 and size[0] == w) return;
        for (&bufs) |*b| if (b.wl) |x| c.wl_buffer_destroy(x);
        if (map.len > 0) _ = c.munmap(map.ptr, map.len);
        const fd = c.memfd_create("edith-monitor", c.MFD_CLOEXEC);
        if (fd < 0 or c.ftruncate(fd, @intCast(n * 8)) != 0) return error.NoMemory;
        defer _ = c.close(fd);
        const m = c.mmap(null, n * 8, c.PROT_READ | c.PROT_WRITE, c.MAP_SHARED, fd, 0);
        if (m == c.MAP_FAILED) return error.NoMemory;
        map = @as([*]align(4096) u8, @ptrCast(@alignCast(m)))[0 .. n * 8];
        const pool = c.wl_shm_create_pool(shm, fd, @intCast(n * 8));
        defer c.wl_shm_pool_destroy(pool);
        for (&bufs, 0..) |*b, i| {
            b.* = .{ .wl = c.wl_shm_pool_create_buffer(pool, @intCast(i * n * 4), w, h, w * 4, c.WL_SHM_FORMAT_XRGB8888), .px = @as([*]u32, @ptrCast(map.ptr))[i * n ..][0..n] };
            _ = c.wl_buffer_add_listener(b.wl, &buffer_l, b);
        }
        size = .{ w, h };
        fresh = true;
    }
    var size: [2]i32 = .{ 0, 0 };
    var fresh = true; // nothing has been shown at this size

    /// Hands over the back buffer, unless it is the same as what is on the screen.
    fn present(back: usize) void {
        if (!fresh and std.mem.eql(u32, bufs[0].px, bufs[1].px)) return;
        fresh = false;
        bufs[back].busy = true;
        front = back;
        c.wl_surface_attach(surface, bufs[back].wl, 0, 0);
        c.wl_surface_damage_buffer(surface, 0, 0, w, h);
        c.wl_surface_commit(surface);
    }
};

// cursor-shape-v1 names it for tablets, which this window does not use; without it, the link fails
export const zwp_tablet_tool_v2_interface: c.wl_interface = std.mem.zeroes(c.wl_interface);

fn clock(id: c.clockid_t) f64 {
    var t: c.struct_timespec = undefined;
    _ = c.clock_gettime(id, &t);
    return @as(f64, @floatFromInt(t.tv_sec)) + @as(f64, @floatFromInt(t.tv_nsec)) * 1e-9;
}

pub fn main(init: std.process.Init) !u8 {
    lang.detect();
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const port = if (args.len > 1) std.fmt.parseInt(u16, args[1], 10) catch {
        std.debug.print("{s}: edith-monitor [{s}]\n", .{ lang.tr("usage", "uso"), lang.tr("PORT", "PUERTO") });
        return 2;
    } else 8000;
    const gpa = std.heap.c_allocator;
    var fonts = view.Fonts.open(gpa) catch {
        std.debug.print("edith-monitor: {s}\n", .{lang.tr("fc-match finds no sans font", "fc-match no encuentra una fuente sans")});
        return 1;
    };
    W.fonts = &fonts;
    const dpy = c.wl_display_connect(null) orelse {
        std.debug.print("edith-monitor: {s}\n", .{lang.tr("it needs a Wayland session", "hace falta una sesión de Wayland")});
        return 1;
    };
    defer c.wl_display_disconnect(dpy);
    _ = c.wl_registry_add_listener(c.wl_display_get_registry(dpy), &W.registry_l, null);
    _ = c.wl_display_roundtrip(dpy);
    if (W.comp == null or W.shm == null or W.base == null) return error.CompositorTooOld;
    _ = c.xdg_wm_base_add_listener(W.base, &W.base_l, null);
    if (W.seat) |s| _ = c.wl_seat_add_listener(s, &W.seat_l, null);
    W.surface = c.wl_compositor_create_surface(W.comp);
    const xs = c.xdg_wm_base_get_xdg_surface(W.base, W.surface);
    _ = c.xdg_surface_add_listener(xs, &W.surface_l, null);
    const top = c.xdg_surface_get_toplevel(xs);
    _ = c.xdg_toplevel_add_listener(top, &W.top_l, null);
    c.xdg_toplevel_set_title(top, "Edith");
    c.xdg_toplevel_set_app_id(top, "edith-monitor");
    c.xdg_toplevel_set_min_size(top, view.size[0], view.size[1]);
    // without this protocol (GNOME) the window has no title bar
    if (W.deco) |d| c.zxdg_toplevel_decoration_v1_set_mode(c.zxdg_decoration_manager_v1_get_toplevel_decoration(d, top), c.ZXDG_TOPLEVEL_DECORATION_V1_MODE_SERVER_SIDE);
    c.wl_surface_commit(W.surface);

    var arena: std.heap.ArenaAllocator = .init(gpa);
    var machine: data.Machine = .open();
    var rate: data.Rate = .{};
    var names: data.Names = .{};
    var in: view.Input = undefined;
    var next: f64 = 0;
    var before: f64 = 0;
    while (W.open) {
        const t = clock(c.CLOCK_MONOTONIC);
        if (!W.hidden and t >= next) {
            next = @max(next + 1, t + 0.5);
            _ = arena.reset(.retain_capacity);
            const s = data.stats(arena.allocator(), port);
            const now = clock(c.CLOCK_REALTIME);
            rate.add(s, now, t - before);
            before = t;
            if (s) |x| try names.learn(gpa, arena.allocator(), x);
            in = .{ .page = W.page, .stats = s, .machine = machine.sample(), .rate = &rate, .names = &names, .port = port, .now = now };
            W.tabs = s != null;
            W.dirty = true;
        }
        if (W.ready and W.dirty and !W.hidden and next > 0) {
            try W.resize();
            const back = W.front ^ 1;
            if (!W.bufs[back].busy) {
                in.page, in.hot, in.focus = .{ W.page, W.hot, W.focus };
                view.render(arena.allocator(), .{ .px = W.bufs[back].px, .w = W.w, .h = W.h }, &fonts, in);
                W.present(back);
                W.dirty = false;
            }
        }
        _ = c.wl_display_flush(dpy);
        var p: c.struct_pollfd = .{ .fd = c.wl_display_get_fd(dpy), .events = c.POLLIN, .revents = 0 };
        const wait: c_int = if (W.hidden) -1 else @intFromFloat(@max(0, 1000 * (next - clock(c.CLOCK_MONOTONIC))) + 1);
        if (c.poll(&p, 1, wait) > 0 and c.wl_display_dispatch(dpy) < 0) return 1; // the session ended
    }
    return 0;
}

test "every key and every tab does what it says" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var fonts = try view.Fonts.open(arena.allocator());
    W.fonts = &fonts;
    const press = struct {
        fn f(code: u32) void {
            for ([_]u32{ c.WL_KEYBOARD_KEY_STATE_PRESSED, c.WL_KEYBOARD_KEY_STATE_RELEASED }) |s| W.key(null, null, 0, 0, code, s);
        }
    }.f;
    for ([_]struct { u32, view.Page }{
        .{ c.KEY_TAB, .performance }, .{ c.KEY_RIGHT, .activity }, .{ c.KEY_SPACE, .summary },
        .{ c.KEY_LEFT, .activity },   .{ c.KEY_ENTER, .summary },
    }) |x| {
        press(x[0]);
        try std.testing.expectEqual(x[1], W.page);
    }
    W.key(null, null, 0, 0, c.KEY_LEFTSHIFT, c.WL_KEYBOARD_KEY_STATE_PRESSED);
    press(c.KEY_TAB);
    try std.testing.expectEqual(view.Page.activity, W.page);
    W.key(null, null, 0, 0, c.KEY_LEFTSHIFT, c.WL_KEYBOARD_KEY_STATE_RELEASED);
    press(c.KEY_TAB);
    try std.testing.expectEqual(view.Page.summary, W.page);

    var seen: [3]bool = @splat(false);
    for ([_]bool{ false, true }) |tabs| { // without a server there are no tabs, and a click there does nothing
        W.tabs = tabs;
        var x: i32 = 0;
        while (x < W.w) : (x += 4) {
            W.motion(null, null, 0, x << 8, (W.h - 20) << 8);
            const on = W.hot;
            const before = W.page;
            W.click(null, null, 0, 0, c.BTN_LEFT, c.WL_POINTER_BUTTON_STATE_PRESSED);
            try std.testing.expectEqual(on orelse before, W.page);
            if (on) |p| seen[@backingInt(p)] = true;
        }
        try std.testing.expectEqual([3]bool{ tabs, tabs, tabs }, seen);
    }
    for ([_]u32{ c.KEY_ESC, c.KEY_Q }) |k| {
        W.open = true;
        press(k);
        try std.testing.expect(!W.open);
    }
}

test {
    _ = data;
    _ = draw;
    _ = lang;
    _ = view;
}
