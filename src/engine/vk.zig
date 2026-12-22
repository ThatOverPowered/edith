//! Vulkan with one compute queue and no descriptor sets: shaders get pointers through push constants.
//! EDITH_VALIDATE=1 enables VK_LAYER_KHRONOS_validation and counts its errors.
const std = @import("std");
pub const c = @import("c");

pub const MiB: u64 = 1 << 20;
pub const GiB: u64 = 1 << 30;

/// Push-constant limit for all kernels (RADV allows 256).
pub const max_push: u32 = 128;
/// RADV maxMemoryAllocationSize and maxStorageBufferRange on gfx1201.
pub const max_block: u64 = 4 * GiB;

pub const Where = enum { vram, host_wc, host_cached };

pub const Buf = struct {
    buf: c.VkBuffer = null,
    mem: c.VkDeviceMemory = null,
    addr: u64 = 0,
    map: ?[*]u8 = null,
    size: u64 = 0,
};

/// Slice of a block: an address for shaders, and buffer + offset for copies.
pub const Slice = struct {
    buf: c.VkBuffer,
    off: u64,
    addr: u64,
    size: u64,
    map: ?[*]u8,

    pub fn sub(s: Slice, off: u64, size: u64) Slice {
        std.debug.assert(off + size <= s.size);
        return .{ .buf = s.buf, .off = s.off + off, .addr = s.addr + off, .size = size, .map = if (s.map) |m| m + off else null };
    }
};

pub const Ctx = struct {
    inst: c.VkInstance = null,
    messenger: c.VkDebugUtilsMessengerEXT = null,
    pd: c.VkPhysicalDevice = null,
    dev: c.VkDevice = null,
    q: c.VkQueue = null,
    pool: c.VkCommandPool = null,
    cmd: c.VkCommandBuffer = null, // the one being recorded
    timeline: c.VkSemaphore = null,
    submitted: u64 = 0, // timeline value of the last submit
    layout: c.VkPipelineLayout = null,
    mem: c.VkPhysicalDeviceMemoryProperties = undefined,
    props: c.VkPhysicalDeviceProperties = undefined,
    vram_heap: u32 = 0,
    validate: bool = false,
};

pub var g: Ctx = .{};
/// Validation layer error messages seen so far.
pub var validation_errors: u32 = 0;

pub fn init(app_name: [*:0]const u8) !void {
    g.validate = if (c.getenv("EDITH_VALIDATE")) |v| v[0] == '1' else false;
    var app = info(c.VkApplicationInfo, c.VK_STRUCTURE_TYPE_APPLICATION_INFO);
    app.pApplicationName = app_name;
    app.apiVersion = (1 << 22) | (3 << 12); // Vulkan 1.3
    var ici = info(c.VkInstanceCreateInfo, c.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO);
    ici.pApplicationInfo = &app;
    const layers = [_][*c]const u8{"VK_LAYER_KHRONOS_validation"};
    const inst_exts = [_][*c]const u8{"VK_EXT_debug_utils"};
    var dmci = info(c.VkDebugUtilsMessengerCreateInfoEXT, c.VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT);
    dmci.messageSeverity = c.VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | c.VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    dmci.messageType = c.VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | c.VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | c.VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    dmci.pfnUserCallback = onValidation;
    if (g.validate) {
        ici.enabledLayerCount = layers.len;
        ici.ppEnabledLayerNames = &layers;
        ici.enabledExtensionCount = inst_exts.len;
        ici.ppEnabledExtensionNames = &inst_exts;
        ici.pNext = &dmci; // also covers vkCreateInstance and vkDestroyInstance
    }
    check(c.vkCreateInstance(&ici, null, &g.inst)) catch return error.NoDiscreteGpu; // there is no Vulkan driver
    if (g.validate) {
        const create: c.PFN_vkCreateDebugUtilsMessengerEXT = @ptrCast(c.vkGetInstanceProcAddr(g.inst, "vkCreateDebugUtilsMessengerEXT"));
        try check(create.?(g.inst, &dmci, null, &g.messenger));
    }

    var n: u32 = 0;
    try check(c.vkEnumeratePhysicalDevices(g.inst, &n, null));
    var pds: [8]c.VkPhysicalDevice = undefined;
    n = @min(n, pds.len);
    try check(c.vkEnumeratePhysicalDevices(g.inst, &n, &pds));
    for (pds[0..n]) |pd| {
        c.vkGetPhysicalDeviceProperties(pd, &g.props);
        if (g.props.deviceType == c.VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            g.pd = pd;
            break;
        }
    }
    if (g.pd == null) return error.NoDiscreteGpu;

    // a compute-only queue, if there is one, does not compete with the desktop
    var nq: u32 = 0;
    c.vkGetPhysicalDeviceQueueFamilyProperties(g.pd, &nq, null);
    var qf: [16]c.VkQueueFamilyProperties = undefined;
    nq = @min(nq, qf.len);
    c.vkGetPhysicalDeviceQueueFamilyProperties(g.pd, &nq, &qf);
    var family: ?u32 = null;
    for (qf[0..nq], 0..) |f, i| {
        if (f.queueFlags & c.VK_QUEUE_COMPUTE_BIT != 0 and f.queueFlags & c.VK_QUEUE_GRAPHICS_BIT == 0) {
            family = @intCast(i);
            break;
        }
    }
    if (family == null) {
        for (qf[0..nq], 0..) |f, i| if (f.queueFlags & c.VK_QUEUE_COMPUTE_BIT != 0) {
            family = @intCast(i);
            break;
        };
    }
    const fam = family orelse return error.NoComputeQueue;

    var f11 = info(c.VkPhysicalDeviceVulkan11Features, c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
    var f12 = info(c.VkPhysicalDeviceVulkan12Features, c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
    var f13 = info(c.VkPhysicalDeviceVulkan13Features, c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    var fcm = info(c.VkPhysicalDeviceCooperativeMatrixFeaturesKHR, c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR);
    var f2 = info(c.VkPhysicalDeviceFeatures2, c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
    f2.pNext = &f11;
    f11.pNext = &f12;
    f12.pNext = &f13;
    f13.pNext = &fcm;
    c.vkGetPhysicalDeviceFeatures2(g.pd, &f2);
    if (f12.bufferDeviceAddress == 0 or f12.shaderInt8 == 0 or f12.shaderFloat16 == 0 or f12.storageBuffer8BitAccess == 0 or
        f11.storageBuffer16BitAccess == 0 or f13.synchronization2 == 0 or f13.subgroupSizeControl == 0 or f2.features.shaderInt64 == 0 or
        f2.features.shaderInt16 == 0 or f12.timelineSemaphore == 0 or f12.vulkanMemoryModel == 0 or fcm.cooperativeMatrix == 0)
        return error.MissingFeatures;
    var e2 = info(c.VkPhysicalDeviceFeatures2, c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2);
    e2.features.shaderInt64 = c.VK_TRUE;
    e2.features.shaderInt16 = c.VK_TRUE;
    var e11 = info(c.VkPhysicalDeviceVulkan11Features, c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
    e11.storageBuffer16BitAccess = c.VK_TRUE;
    var e12 = info(c.VkPhysicalDeviceVulkan12Features, c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
    e12.bufferDeviceAddress = c.VK_TRUE;
    e12.shaderInt8 = c.VK_TRUE;
    e12.shaderFloat16 = c.VK_TRUE;
    e12.storageBuffer8BitAccess = c.VK_TRUE;
    e12.timelineSemaphore = c.VK_TRUE;
    e12.vulkanMemoryModel = c.VK_TRUE;
    e12.vulkanMemoryModelDeviceScope = f12.vulkanMemoryModelDeviceScope;
    var e13 = info(c.VkPhysicalDeviceVulkan13Features, c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
    e13.synchronization2 = c.VK_TRUE;
    e13.subgroupSizeControl = c.VK_TRUE;
    e13.computeFullSubgroups = f13.computeFullSubgroups;
    e13.maintenance4 = f13.maintenance4;
    var ecm = info(c.VkPhysicalDeviceCooperativeMatrixFeaturesKHR, c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR);
    ecm.cooperativeMatrix = c.VK_TRUE;
    e2.pNext = &e11;
    e11.pNext = &e12;
    e12.pNext = &e13;
    e13.pNext = &ecm;
    const dev_exts = [_][*c]const u8{ "VK_EXT_memory_budget", "VK_KHR_cooperative_matrix" };
    const prio: f32 = 1.0;
    var qci = info(c.VkDeviceQueueCreateInfo, c.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO);
    qci.queueFamilyIndex = fam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    var dci = info(c.VkDeviceCreateInfo, c.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO);
    dci.pNext = &e2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = @intCast(dev_exts.len);
    dci.ppEnabledExtensionNames = &dev_exts;
    try check(c.vkCreateDevice(g.pd, &dci, null, &g.dev));
    c.vkGetDeviceQueue(g.dev, fam, 0, &g.q);

    var cpci = info(c.VkCommandPoolCreateInfo, c.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO);
    cpci.flags = c.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = fam;
    try check(c.vkCreateCommandPool(g.dev, &cpci, null, &g.pool));
    var sti = info(c.VkSemaphoreTypeCreateInfo, c.VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO);
    sti.semaphoreType = c.VK_SEMAPHORE_TYPE_TIMELINE;
    var sci = info(c.VkSemaphoreCreateInfo, c.VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO);
    sci.pNext = &sti;
    try check(c.vkCreateSemaphore(g.dev, &sci, null, &g.timeline));
    const pcr = c.VkPushConstantRange{ .stageFlags = c.VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = max_push };
    var plci = info(c.VkPipelineLayoutCreateInfo, c.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO);
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    try check(c.vkCreatePipelineLayout(g.dev, &plci, null, &g.layout));

    c.vkGetPhysicalDeviceMemoryProperties(g.pd, &g.mem);
    for (0..g.mem.memoryHeapCount) |h| {
        if (g.mem.memoryHeaps[h].flags & c.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT != 0) {
            g.vram_heap = @intCast(h);
            break;
        }
    }
}

fn onValidation(
    severity: c.VkDebugUtilsMessageSeverityFlagBitsEXT,
    _: c.VkDebugUtilsMessageTypeFlagsEXT,
    data: [*c]const c.VkDebugUtilsMessengerCallbackDataEXT,
    _: ?*anyopaque,
) callconv(.c) c.VkBool32 {
    const is_error = severity & c.VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT != 0;
    if (is_error) validation_errors += 1;
    std.debug.print("[validation {s}] {s}\n", .{ if (is_error) "ERROR" else "warning", std.mem.span(data.*.pMessage) });
    return c.VK_FALSE;
}

/// VRAM heap budget and usage from VK_EXT_memory_budget (the desktop counts too).
pub fn vramBudget() struct { size: u64, budget: u64, usage: u64 } {
    var budget = info(c.VkPhysicalDeviceMemoryBudgetPropertiesEXT, c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT);
    var mp2 = info(c.VkPhysicalDeviceMemoryProperties2, c.VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2);
    mp2.pNext = &budget;
    c.vkGetPhysicalDeviceMemoryProperties2(g.pd, &mp2);
    const h = g.vram_heap;
    return .{ .size = mp2.memoryProperties.memoryHeaps[h].size, .budget = budget.heapBudget[h], .usage = budget.heapUsage[h] };
}

fn memType(bits: u32, want: u32, avoid: u32) ?u32 {
    for (0..g.mem.memoryTypeCount) |i| {
        const f = g.mem.memoryTypes[i].propertyFlags;
        if (bits & (@as(u32, 1) << @intCast(i)) != 0 and f & want == want and f & avoid == 0) return @intCast(i);
    }
    return null;
}

pub fn alloc(size: u64, where: Where) !Buf {
    std.debug.assert(size > 0 and size <= max_block);
    var b = Buf{ .size = size };
    var bci = info(c.VkBufferCreateInfo, c.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO);
    bci.size = size;
    bci.usage = c.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | c.VK_BUFFER_USAGE_TRANSFER_SRC_BIT | c.VK_BUFFER_USAGE_TRANSFER_DST_BIT | c.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    try check(c.vkCreateBuffer(g.dev, &bci, null, &b.buf));
    errdefer c.vkDestroyBuffer(g.dev, b.buf, null);
    var req: c.VkMemoryRequirements = undefined;
    c.vkGetBufferMemoryRequirements(g.dev, b.buf, &req);
    const host = c.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | c.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const type_index = switch (where) {
        .vram => memType(req.memoryTypeBits, c.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, c.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT),
        .host_wc => memType(req.memoryTypeBits, host, c.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | c.VK_MEMORY_PROPERTY_HOST_CACHED_BIT),
        .host_cached => memType(req.memoryTypeBits, host | c.VK_MEMORY_PROPERTY_HOST_CACHED_BIT, c.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    } orelse return error.NoMemoryType;
    var flags = info(c.VkMemoryAllocateFlagsInfo, c.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO);
    flags.flags = c.VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    var mai = info(c.VkMemoryAllocateInfo, c.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO);
    mai.pNext = &flags;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = type_index;
    try check(c.vkAllocateMemory(g.dev, &mai, null, &b.mem));
    errdefer c.vkFreeMemory(g.dev, b.mem, null);
    try check(c.vkBindBufferMemory(g.dev, b.buf, b.mem, 0));
    if (where != .vram) {
        var p: ?*anyopaque = null;
        try check(c.vkMapMemory(g.dev, b.mem, 0, size, 0, &p));
        b.map = @ptrCast(p);
    }
    var bai = info(c.VkBufferDeviceAddressInfo, c.VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO);
    bai.buffer = b.buf;
    b.addr = c.vkGetBufferDeviceAddress(g.dev, &bai);
    return b;
}

pub fn free(b: Buf) void {
    c.vkDestroyBuffer(g.dev, b.buf, null);
    c.vkFreeMemory(g.dev, b.mem, null);
}

pub fn whole(b: Buf) Slice {
    return .{ .buf = b.buf, .off = 0, .addr = b.addr, .size = b.size, .map = b.map };
}

/// Bump arena in blocks of up to 4 GiB. A slice never spans two: shaders address it as one array.
pub const Arena = struct {
    where: Where,
    planned: [16]u64 = @splat(0),
    blocks: [16]Buf = undefined,
    n_blocks: u32 = 0,
    used: u64 = 0, // bytes used in the last block

    /// Everything `alloc` will be asked for, in order: it fixes the size of each block.
    pub fn plan(self: *Arena, sizes: []const u64) !void {
        std.debug.assert(self.n_blocks == 0);
        self.planned = @splat(0);
        var n: usize = 0;
        var used: u64 = 0;
        for (sizes) |size| {
            if (size > max_block) return error.ChunkLargerThanBlock;
            const off = std.mem.alignForward(u64, used, 256);
            if (n == 0 or off + size > max_block) {
                if (n == self.planned.len) return error.TooManyBlocks;
                n += 1;
                used = size;
            } else used = off + size;
            self.planned[n - 1] = used;
        }
    }

    pub fn alloc(self: *Arena, size: u64) !Slice {
        std.debug.assert(size > 0);
        const off = std.mem.alignForward(u64, self.used, 256);
        if (self.n_blocks == 0 or off + size > self.blocks[self.n_blocks - 1].size) {
            if (self.n_blocks == self.blocks.len) return error.TooManyBlocks;
            const bs = self.planned[self.n_blocks];
            if (size > bs) return error.OutsidePlan;
            self.blocks[self.n_blocks] = try vk_alloc(bs, self.where);
            self.n_blocks += 1;
            self.used = size;
            const b = self.blocks[self.n_blocks - 1];
            return .{ .buf = b.buf, .off = 0, .addr = b.addr, .size = size, .map = b.map };
        }
        const b = self.blocks[self.n_blocks - 1];
        self.used = off + size;
        return .{ .buf = b.buf, .off = off, .addr = b.addr + off, .size = size, .map = if (b.map) |m| m + off else null };
    }

    pub fn reserved(self: *const Arena) u64 {
        var t: u64 = 0;
        for (self.blocks[0..self.n_blocks]) |b| t += b.size;
        return t;
    }

    pub fn deinit(self: *Arena) void {
        for (self.blocks[0..self.n_blocks]) |b| free(b);
        self.n_blocks = 0;
    }
};

const vk_alloc = alloc;

/// `sg`: required subgroup size (32 or 64), 0 = the driver's choice.
pub fn pipeline(code: []const u8, sg: u32) !c.VkPipeline {
    std.debug.assert(code.len % 4 == 0);
    // @embedFile gives weak alignment: copy when needed (@alignCast only when already aligned)
    var owned: ?[]u32 = null;
    defer if (owned) |w| std.heap.c_allocator.free(w);
    const words: [*]const u32 = if (@intFromPtr(code.ptr) % 4 == 0) @ptrCast(@alignCast(code.ptr)) else blk: {
        const w = try std.heap.c_allocator.alloc(u32, code.len / 4);
        @memcpy(std.mem.sliceAsBytes(w), code);
        owned = w;
        break :blk w.ptr;
    };
    var smci = info(c.VkShaderModuleCreateInfo, c.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO);
    smci.codeSize = code.len;
    smci.pCode = words;
    var sm: c.VkShaderModule = null;
    try check(c.vkCreateShaderModule(g.dev, &smci, null, &sm));
    defer c.vkDestroyShaderModule(g.dev, sm, null);
    var rss = info(c.VkPipelineShaderStageRequiredSubgroupSizeCreateInfo, c.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO);
    rss.requiredSubgroupSize = sg;
    var stage = info(c.VkPipelineShaderStageCreateInfo, c.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO);
    stage.stage = c.VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = sm;
    stage.pName = "main";
    if (sg != 0) {
        stage.pNext = &rss;
        stage.flags = c.VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    }
    var cpci = info(c.VkComputePipelineCreateInfo, c.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO);
    cpci.stage = stage;
    cpci.layout = g.layout;
    var p: c.VkPipeline = null;
    try check(c.vkCreateComputePipelines(g.dev, null, 1, &cpci, null, &p));
    return p;
}

pub fn destroyPipeline(p: c.VkPipeline) void {
    c.vkDestroyPipeline(g.dev, p, null);
}

pub fn newCmd() !c.VkCommandBuffer {
    var cbai = info(c.VkCommandBufferAllocateInfo, c.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO);
    cbai.commandPool = g.pool;
    cbai.level = c.VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    var cmd: c.VkCommandBuffer = null;
    try check(c.vkAllocateCommandBuffers(g.dev, &cbai, &cmd));
    return cmd;
}

/// Starts recording into `cmd`, which must not be in flight. It can be submitted again after it finishes.
pub fn begin(cmd: c.VkCommandBuffer) !void {
    if (g.cmd != null) @panic("a command buffer is already being recorded"); // it would lose half its commands
    try check(c.vkResetCommandBuffer(cmd, 0));
    var bi = info(c.VkCommandBufferBeginInfo, c.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO);
    try check(c.vkBeginCommandBuffer(cmd, &bi));
    g.cmd = cmd;
    if (prof_on) {
        if (prof_pool == null) {
            var qi = info(c.VkQueryPoolCreateInfo, c.VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO);
            qi.queryType = c.VK_QUERY_TYPE_TIMESTAMP;
            qi.queryCount = prof_max;
            try check(c.vkCreateQueryPool(g.dev, &qi, null, &prof_pool));
        }
        c.vkCmdResetQueryPool(cmd, prof_pool, 0, prof_max);
        prof_n = 0;
        prof_cur = "";
        profStamp();
    }
}

pub fn end() !void {
    if (prof_on) profStamp();
    try check(c.vkEndCommandBuffer(g.cmd));
    g.cmd = null;
}

/// Submits a recorded command buffer; returns the ticket for `wait`.
pub fn submit(cmd: c.VkCommandBuffer) !u64 {
    var cbi = info(c.VkCommandBufferSubmitInfo, c.VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO);
    cbi.commandBuffer = cmd;
    var sig = info(c.VkSemaphoreSubmitInfo, c.VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO);
    sig.semaphore = g.timeline;
    sig.value = g.submitted + 1;
    sig.stageMask = c.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    var si = info(c.VkSubmitInfo2, c.VK_STRUCTURE_TYPE_SUBMIT_INFO_2);
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &cbi;
    si.signalSemaphoreInfoCount = 1;
    si.pSignalSemaphoreInfos = &sig;
    try check(c.vkQueueSubmit2(g.q, 1, &si, null));
    g.submitted += 1;
    return g.submitted;
}

pub fn wait(ticket: u64) !void {
    var wi = info(c.VkSemaphoreWaitInfo, c.VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO);
    wi.semaphoreCount = 1;
    wi.pSemaphores = &g.timeline;
    wi.pValues = &ticket;
    const r = c.vkWaitSemaphores(g.dev, &wi, 60 * std.time.ns_per_s);
    if (r == c.VK_TIMEOUT) return error.GpuTimeout;
    try check(r);
}

// With prof_on, each barrier writes a timestamp: the interval between two is the time of the kernels in between, drain
// included, and `prof_cur` names them.
pub var prof_on = false;
const prof_max = 8192;
var prof_pool: c.VkQueryPool = null;
pub var prof_n: u32 = 0;
pub var prof_tag: [prof_max][]const u8 = undefined;
pub var prof_cur: []const u8 = "";

fn profStamp() void {
    if (prof_n >= prof_max) return;
    // TOP_OF_PIPE: the CP writes it on arrival, past the barrier (ALL_COMMANDS added ~40 us per interval)
    c.vkCmdWriteTimestamp2(g.cmd, c.VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, prof_pool, prof_n);
    prof_tag[prof_n] = prof_cur;
    prof_cur = "";
    prof_n += 1;
}

/// After the wait: ns of each interval (out[i] = from timestamp i-1 to i, labelled by prof_tag[i]).
pub fn profRead(out: []f64) !u32 {
    var t: [prof_max]u64 = undefined;
    try check(c.vkGetQueryPoolResults(g.dev, prof_pool, 0, prof_n, prof_n * 8, &t, 8, c.VK_QUERY_RESULT_64_BIT | c.VK_QUERY_RESULT_WAIT_BIT));
    for (1..prof_n) |i| out[i] = @as(f64, @floatFromInt(t[i] - t[i - 1])) * g.props.limits.timestampPeriod;
    return prof_n;
}

/// Records a dispatch. `pc` is the kernel's extern push-constant struct (<= max_push bytes).
pub fn dispatch(p: c.VkPipeline, pc: anytype, x: u32, y: u32, zz: u32) void {
    std.debug.assert(p != null and x > 0 and y > 0 and zz > 0);
    const T = @TypeOf(pc);
    comptime std.debug.assert(@sizeOf(T) <= max_push);
    c.vkCmdBindPipeline(g.cmd, c.VK_PIPELINE_BIND_POINT_COMPUTE, p);
    c.vkCmdPushConstants(g.cmd, g.layout, c.VK_SHADER_STAGE_COMPUTE_BIT, 0, @sizeOf(T), &pc);
    c.vkCmdDispatch(g.cmd, x, y, zz);
}

pub fn copy(src: Slice, dst: Slice, size: u64) void {
    std.debug.assert(size <= src.size and size <= dst.size);
    const r = c.VkBufferCopy{ .srcOffset = src.off, .dstOffset = dst.off, .size = size };
    c.vkCmdCopyBuffer(g.cmd, src.buf, dst.buf, 1, &r);
}

pub fn copyRegions(src: c.VkBuffer, dst: c.VkBuffer, r: []const c.VkBufferCopy) void {
    c.vkCmdCopyBuffer(g.cmd, src, dst, @intCast(r.len), r.ptr);
}

pub fn fill(dst: Slice, value: u32) void {
    c.vkCmdFillBuffer(g.cmd, dst.buf, dst.off, dst.size, value);
}

fn memBarrier(dst_stage: u64, dst_access: u64) void {
    var mb = info(c.VkMemoryBarrier2, c.VK_STRUCTURE_TYPE_MEMORY_BARRIER_2);
    mb.srcStageMask = c.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | c.VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    mb.srcAccessMask = c.VK_ACCESS_2_SHADER_WRITE_BIT | c.VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = dst_stage;
    mb.dstAccessMask = dst_access;
    var dep = info(c.VkDependencyInfo, c.VK_STRUCTURE_TYPE_DEPENDENCY_INFO);
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    c.vkCmdPipelineBarrier2(g.cmd, &dep);
}

/// Between two compute or copy operations that depend on each other.
pub fn barrier() void {
    memBarrier(c.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | c.VK_PIPELINE_STAGE_2_TRANSFER_BIT, c.VK_ACCESS_2_SHADER_READ_BIT | c.VK_ACCESS_2_SHADER_WRITE_BIT | c.VK_ACCESS_2_TRANSFER_READ_BIT | c.VK_ACCESS_2_TRANSFER_WRITE_BIT);
    if (prof_on) profStamp();
}

/// Makes earlier writes visible to the host (before reading mapped memory).
pub fn toHost() void {
    memBarrier(c.VK_PIPELINE_STAGE_2_HOST_BIT, c.VK_ACCESS_2_HOST_READ_BIT);
}

pub fn info(comptime T: type, s_type: c.VkStructureType) T {
    var v = std.mem.zeroes(T);
    v.sType = s_type;
    return v;
}

pub fn check(r: c.VkResult) !void {
    if (r != c.VK_SUCCESS) {
        std.debug.print("Vulkan error: VkResult {d}\n", .{r});
        return error.Vulkan;
    }
}
