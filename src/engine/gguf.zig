//! GGUF v3 reader over a read-only mmap: metadata (decoded on request) and the tensor table.
//! Each tensor's byte size comes from the offsets.
const std = @import("std");
const c = @import("c");

pub const Type = enum(u32) {
    f32 = 0, f16 = 1, q4_0 = 2, q4_1 = 3, q5_0 = 6, q5_1 = 7, q8_0 = 8, q8_1 = 9, q2_k = 10, q3_k = 11,
    q4_k = 12, q5_k = 13, q6_k = 14, q8_k = 15, iq2_xxs = 16, iq2_xs = 17, iq3_xxs = 18, iq1_s = 19,
    iq4_nl = 20, iq3_s = 21, iq2_s = 22, iq4_xs = 23, i8 = 24, i16 = 25, i32 = 26, i64 = 27, f64 = 28,
    iq1_m = 29, bf16 = 30, _,

    /// (elements per block, bytes per block)
    pub fn block(t: Type) ?struct { u32, u32 } {
        return switch (t) {
            .f32 => .{ 1, 4 }, .f16, .bf16 => .{ 1, 2 }, .q4_0 => .{ 32, 18 }, .q4_1 => .{ 32, 20 },
            .q5_0 => .{ 32, 22 }, .q5_1 => .{ 32, 24 }, .q8_0 => .{ 32, 34 }, .q2_k => .{ 256, 84 },
            .q3_k => .{ 256, 110 }, .q4_k => .{ 256, 144 }, .q5_k => .{ 256, 176 }, .q6_k => .{ 256, 210 },
            .iq2_xxs => .{ 256, 66 }, .iq2_xs => .{ 256, 74 }, .iq3_xxs => .{ 256, 98 }, .iq1_s => .{ 256, 50 },
            .iq4_nl => .{ 32, 18 }, .iq3_s => .{ 256, 110 }, .iq2_s => .{ 256, 82 }, .iq4_xs => .{ 256, 136 },
            .iq1_m => .{ 256, 56 }, .i8 => .{ 1, 1 }, .i16 => .{ 1, 2 }, .i32 => .{ 1, 4 }, .i64, .f64 => .{ 1, 8 },
            else => null,
        };
    }

    pub fn rowBytes(t: Type, n: u64) u64 {
        const b = t.block().?;
        std.debug.assert(n % b[0] == 0);
        return n / b[0] * b[1];
    }
};

pub const VType = enum(u32) { u8 = 0, i8 = 1, u16 = 2, i16 = 3, u32 = 4, i32 = 5, f32 = 6, bool = 7, string = 8, array = 9, u64 = 10, i64 = 11, f64 = 12, _ };

pub const Kv = struct { key: []const u8, vtype: VType, pos: usize };

pub const Tensor = struct {
    name: []const u8,
    dims: [4]u64 = .{ 1, 1, 1, 1 },
    n_dims: u32,
    type: Type,
    offset: u64, // from the start of the data section
    bytes: u64, // up to the next tensor (alignment padding included)
    data: []const u8, // the tensor's exact bytes inside the mmap

    pub fn elems(t: Tensor) u64 {
        return t.dims[0] * t.dims[1] * t.dims[2] * t.dims[3];
    }
};

pub const File = struct {
    map: []align(std.heap.page_size_min) const u8,
    kvs: []Kv,
    tensors: []Tensor,

    pub fn open(gpa: std.mem.Allocator, path: [*:0]const u8) !File {
        const fd = c.open(path, c.O_RDONLY);
        if (fd < 0) {
            std.debug.print("cannot open {s}\n", .{path});
            return error.CannotOpen;
        }
        defer _ = c.close(fd);
        var st: c.struct_stat = undefined;
        if (c.fstat(fd, &st) != 0) return error.CannotOpen;
        const size: usize = @intCast(st.st_size);
        const p = c.mmap(null, size, c.PROT_READ, c.MAP_SHARED, fd, 0);
        if (p == null or @intFromPtr(p.?) == std.math.maxInt(usize)) return error.MmapFailed;
        const map = @as([*]align(std.heap.page_size_min) const u8, @ptrCast(@alignCast(p.?)))[0..size];
        errdefer _ = c.munmap(p, size);

        var r = Reader{ .b = map, .pos = 0 };
        if (!std.mem.eql(u8, try r.bytes(4), "GGUF")) return error.NotGguf;
        if (try r.int(u32) != 3) return error.GgufVersion;
        const n_tensors = try r.int(u64);
        const n_kv = try r.int(u64);
        const kvs = try gpa.alloc(Kv, @intCast(n_kv));
        errdefer gpa.free(kvs);
        var alignment: u64 = 32;
        for (kvs) |*kv| {
            kv.key = try r.str();
            kv.vtype = @enumFromInt(try r.int(u32));
            kv.pos = r.pos;
            if (std.mem.eql(u8, kv.key, "general.alignment") and kv.vtype == .u32) {
                var ra = Reader{ .b = map, .pos = r.pos };
                alignment = try ra.int(u32);
            }
            try r.skip(kv.vtype);
        }
        const tensors = try gpa.alloc(Tensor, @intCast(n_tensors));
        errdefer gpa.free(tensors);
        for (tensors) |*t| {
            t.* = .{ .name = try r.str(), .n_dims = try r.int(u32), .type = undefined, .offset = 0, .bytes = 0, .data = &.{} };
            if (t.n_dims > 4) return error.TooManyDimensions;
            for (0..t.n_dims) |d| t.dims[d] = try r.int(u64);
            t.type = @enumFromInt(try r.int(u32));
            t.offset = try r.int(u64);
        }
        const data_start: usize = @intCast(std.mem.alignForward(u64, r.pos, alignment));
        if (data_start > size) return error.TruncatedGguf;

        // Bytes from offset differences (in offset order), checked against the block size.
        const order = try gpa.alloc(u32, tensors.len);
        defer gpa.free(order);
        for (order, 0..) |*o, i| o.* = @intCast(i);
        std.mem.sort(u32, order, tensors, struct {
            fn lt(ts: []Tensor, a: u32, b: u32) bool {
                return ts[a].offset < ts[b].offset;
            }
        }.lt);
        if (order.len > 0 and tensors[order[order.len - 1]].offset > size - data_start) return error.TruncatedGguf; // half downloaded
        for (order, 0..) |ti, k| {
            const t = &tensors[ti];
            const end: u64 = if (k + 1 < order.len) tensors[order[k + 1]].offset else size - data_start;
            t.bytes = end - t.offset;
            const blk = t.type.block() orelse return error.UnknownType;
            const exact = t.elems() / blk[0] * blk[1];
            if (t.elems() % blk[0] != 0 or exact > t.bytes or (k + 1 < order.len and t.bytes >= exact + alignment)) return error.InconsistentParse;
            t.data = map[data_start + @as(usize, @intCast(t.offset)) ..][0..@intCast(exact)];
        }
        return .{ .map = map, .kvs = kvs, .tensors = tensors };
    }

    pub fn close(self: *File, gpa: std.mem.Allocator) void {
        gpa.free(self.kvs);
        gpa.free(self.tensors);
        _ = c.munmap(@ptrCast(@constCast(self.map.ptr)), self.map.len);
    }

    pub fn find(self: *const File, key: []const u8) ?Kv {
        for (self.kvs) |kv| if (std.mem.eql(u8, kv.key, key)) return kv;
        return null;
    }

    pub fn tensor(self: *const File, name: []const u8) ?*const Tensor {
        for (self.tensors) |*t| if (std.mem.eql(u8, t.name, name)) return t;
        return null;
    }

    pub fn str(self: *const File, key: []const u8) ![]const u8 {
        const kv = self.find(key) orelse return error.MissingMetadata;
        if (kv.vtype != .string) return error.WrongMetadataType;
        var r = Reader{ .b = self.map, .pos = kv.pos };
        return r.str();
    }

    /// Metadata array: element type, element count and a reader positioned at the first one.
    pub fn array(self: *const File, key: []const u8) !struct { etype: VType, len: u64, r: Reader } {
        const kv = self.find(key) orelse return error.MissingMetadata;
        if (kv.vtype != .array) return error.WrongMetadataType;
        var r = Reader{ .b = self.map, .pos = kv.pos };
        const et: VType = @enumFromInt(try r.int(u32));
        const n = try r.int(u64);
        return .{ .etype = et, .len = n, .r = r };
    }
};

pub const Reader = struct {
    b: []const u8,
    pos: usize,

    pub fn bytes(r: *Reader, n: usize) ![]const u8 {
        if (n > r.b.len - r.pos) return error.TruncatedGguf;
        defer r.pos += n;
        return r.b[r.pos..][0..n];
    }

    pub fn int(r: *Reader, comptime T: type) !T {
        return std.mem.readInt(T, (try r.bytes(@sizeOf(T)))[0..@sizeOf(T)], .little);
    }

    pub fn str(r: *Reader) ![]const u8 {
        return r.bytes(@intCast(try r.int(u64)));
    }

    pub fn skip(r: *Reader, vt: VType) !void {
        switch (vt) {
            .u8, .i8, .bool => r.pos += 1,
            .u16, .i16 => r.pos += 2,
            .u32, .i32, .f32 => r.pos += 4,
            .u64, .i64, .f64 => r.pos += 8,
            .string => _ = try r.str(),
            .array => {
                const et: VType = @enumFromInt(try r.int(u32));
                const n = try r.int(u64);
                for (0..@intCast(n)) |_| try r.skip(et);
            },
            _ => return error.WrongMetadataType,
        }
        if (r.pos > r.b.len) return error.TruncatedGguf;
    }
};
