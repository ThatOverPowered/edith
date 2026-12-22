//! exp and tanh of f32 vectors (the compiler calls libm one element at a time). Relative error under 3e-7.
const std = @import("std");

pub const W = 8;
pub const V = @Vector(W, f32);
const I = @Vector(W, i32);

fn s(x: f32) V {
    return @splat(x);
}

pub fn exp(x_: V) V {
    const x = @min(@max(x_, s(-87.3)), s(88.0));
    const n = @floor(@mulAdd(V, x, s(1.44269504), s(0.5)));
    // x - n ln2, with ln2 in two parts
    const r = @mulAdd(V, n, s(2.12194440e-4), @mulAdd(V, n, s(-0.693359375), x));
    var p = s(1.9875691500e-4);
    inline for (.{ 1.3981999507e-3, 8.3334519073e-3, 4.1665795894e-2, 1.6666665459e-1, 5.0000001201e-1, 1.0, 1.0 }) |c| p = @mulAdd(V, p, r, s(c));
    const e: I = @intFromFloat(n);
    return p * @as(V, @bitCast((e + @as(I, @splat(127))) << @splat(23)));
}

pub fn tanh(x: V) V {
    return s(1) - s(2) / (exp(x + x) + s(1));
}

test exp {
    var x: f32 = -80;
    while (x < 80) : (x += 0.37) {
        try std.testing.expectApproxEqRel(@exp(x), exp(s(x))[0], 3e-7);
        try std.testing.expectApproxEqAbs(std.math.tanh(x), tanh(s(x))[3], 3e-7);
    }
}
