"""Specialise the installed coarse local-inertial hydraulic kernels.

Keep the unfused donor factors in a single reusable workspace. This makes
each face write independent in reverse even when both neighbouring cells
are active. All control-volume laws are the existing solver functions.
"""

import ast
from functools import lru_cache
import inspect

import warp as wp

from . import local_inertial_kernels as li
from . import structure_kernels as links
from .local_inertial_kernels import _apply_source_state, _outflow_limiter_alphas
from .hydraulic_kernels import (
    _Direction, _ZERO, _arc_direction, _bounded_acos, _root, _source, tangent_arguments,
)


@wp.kernel
def forcing(
    schedule: wp.array2d(dtype=wp.float64),
    values: wp.array(dtype=wp.float64),
    base: wp.array2d(dtype=wp.float64),
    types: wp.array2d(dtype=int),
    axis: int, step_index: int,
    out: wp.array2d(dtype=wp.float64),
):
    j, i = wp.tid()
    node = int(schedule[step_index, 0])
    sample = wp.float64(0.0)
    if node >= 0:
        if node == values.shape[0]-1:
            sample = values[node]
        else:
            slope = (values[node+1] - values[node]) / schedule[step_index, 2]
            sample = slope * schedule[step_index, 1] + values[node]
    if axis == 0:
        out[j, i] = base[j, i] * sample
    else:
        kind = types[j, i]
        if (kind == 3 or (axis == 1 and (kind == 5 or kind == 10))
                or (axis == 2 and (kind == 4 or kind == 11))):
            out[j, i] = sample
        else:
            out[j, i] = base[j, i]


@wp.kernel
def factors(
    depth: wp.array2d(dtype=wp.float64),
    qx: wp.array2d(dtype=wp.float64),
    qy: wp.array2d(dtype=wp.float64),
    active: wp.array2d(dtype=int),
    bx: wp.array2d(dtype=int),
    by: wp.array2d(dtype=int),
    dx: wp.float64, dy: wp.float64, dt: wp.float64,
    epsilon: wp.float64, mode: int,
    ordinary: wp.array2d(dtype=wp.float64),
    free: wp.array2d(dtype=wp.float64),
    metrics: wp.array2d(dtype=wp.float64),
):
    j, i = wp.tid()
    if metrics.shape[0] != 0:
        dx = wp.float64(metrics[i, 0])
        dy = wp.float64(metrics[depth.shape[1] + 1 + j, 0])
    if active[j, i] == 1:
        alpha, beta = _outflow_limiter_alphas(
            j, i, depth, qx[j, i+1], qx[j, i], qy[j+1, i], qy[j, i],
            bx, by, dx, dy, dt, epsilon, mode,
        )
        ordinary[j, i] = alpha
        free[j, i] = beta
    else:
        ordinary[j, i] = wp.float64(1.0)
        free[j, i] = wp.float64(1.0)


@wp.kernel
def exchange(
    depth: wp.array2d(dtype=wp.float64),
    history: wp.array2d(dtype=wp.float64),
    budget: wp.array2d(dtype=wp.float64),
    rain: wp.array2d(dtype=wp.float64),
    other: wp.array2d(dtype=wp.float64),
    external: wp.array2d(dtype=wp.float64),
    capacity: wp.array2d(dtype=wp.float64),
    f0: wp.array2d(dtype=wp.float64),
    fd: wp.array2d(dtype=wp.float64),
    conductivity: wp.array2d(dtype=wp.float64),
    ks: wp.array2d(dtype=wp.float64),
    psi: wp.array2d(dtype=wp.float64),
    deficit: wp.array2d(dtype=wp.float64),
    qx: wp.array2d(dtype=wp.float64),
    qy: wp.array2d(dtype=wp.float64),
    active: wp.array2d(dtype=int),
    excluded: wp.array2d(dtype=int),
    method: int, mode: int, wet: wp.float64, capped: int,
    committed: int, dx: wp.float64, dy: wp.float64, dt: wp.float64,
    out_h: wp.array2d(dtype=wp.float64),
    out_f: wp.array2d(dtype=wp.float64),
    out_b: wp.array2d(dtype=wp.float64),
    uptake: wp.array2d(dtype=wp.float64),
    metrics: wp.array2d(dtype=wp.float64),
):
    j, i = wp.tid()
    if metrics.shape[0] != 0:
        dx = wp.float64(metrics[i, 0])
        dy = wp.float64(metrics[depth.shape[1] + 1 + j, 0])
    if active[j, i] != 1:
        out_h[j, i] = depth[j, i]
        out_f[j, i] = history[j, i]
        out_b[j, i] = budget[j, i]
        uptake[j, i] = wp.float64(0.0)
        return
    drain = wp.float64(0.0)
    if committed == 1:
        drain = dt * (
            (wp.max(wp.float64(0.0), qx[j, i+1]) + wp.max(wp.float64(0.0), -qx[j, i])) / dx
            + (wp.max(wp.float64(0.0), qy[j+1, i]) + wp.max(wp.float64(0.0), -qy[j, i])) / dy
        )
    h, f, b, r, o, g, sink = _apply_source_state(
        depth[j, i], rain[j, i], other[j, i], external[j, i], capacity[j, i],
        f0[j, i], fd[j, i], conductivity[j, i], ks[j, i], psi[j, i],
        deficit[j, i], history[j, i], method, 0, wp.float64(1.0),
        dt, mode, wet, drain, committed, excluded[j, i], capped, budget[j, i],
    )
    out_h[j, i] = h
    out_f[j, i] = f
    out_b[j, i] = b
    uptake[j, i] = sink


@wp.kernel
def physical_openings(
    kind: wp.array(dtype=wp.int32),
    width: wp.array(dtype=wp.float64), height: wp.array(dtype=wp.float64),
    invert_a: wp.array(dtype=wp.float64), invert_b: wp.array(dtype=wp.float64),
    effective_height: wp.array(dtype=wp.float64), effective_b: wp.array(dtype=wp.float64),
):
    idx = wp.tid()
    # The solver stores circular diameter twice, and uses one bridge
    # opening elevation at both ends. Differentiate one surveyed value.
    effective_height[idx] = width[idx] if kind[idx] == 0 else height[idx]
    effective_b[idx] = invert_a[idx] if kind[idx] == 4 else invert_b[idx]


@lru_cache(maxsize=None)
def _arguments(fn):
    if fn in (li.update_qx_kernel, li.update_qy_kernel):
        # The accepted dt is replayed from the schedule. The device-loop
        # control buffer is empty during differentiation.
        names = tuple(inspect.signature(fn.func).parameters)
        return tuple(i for i in tangent_arguments(fn) if names[i] != "control")
    if fn is links.snapshot_structure_endpoints:
        # This kernel names its adjustable elevation argument "bed".
        # Full SWE holds bed fixed, the local-inertial path does not.
        return (0, 1, 5, 6, 7)
    if fn is links.calculate_structure_requests:
        return (0, 1, *range(7, 19), 20, 21, 22)
    if fn is links.apply_structure_requests:
        return (0, 4, 5, 6, 11, 13)
    return tangent_arguments(fn)


class _Fields(_Direction):
    def __init__(self, node, scope, fn):
        super().__init__(node, scope, fn)
        self.indices = _arguments(fn)

    def block(self, statements):
        # Structure requests and donor/receiver depth updates are the only
        # active atomic sums. Diagnostic ledger atomics remain passive.
        result = []
        for stmt in statements:
            if (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)
                    and ast.unparse(stmt.value.func) == "wp.atomic_add"):
                args = stmt.value.args
                target = ast.unparse(args[0])
                if target in {"donor_requested", "depth"}:
                    indices = ", ".join(ast.unparse(index) for index in args[1:-1])
                    value = self.diff(args[-1])
                    result.extend(ast.parse(f"wp.atomic_add(d_{target}, {indices}, {value})").body)
                    continue
            result.extend(super().block([stmt]))
        return result

    def diff(self, expr):
        if isinstance(expr, ast.Tuple):
            return "(" + ", ".join(self.diff(v) or _ZERO for v in expr.elts) + ")"
        return super().diff(expr)

    def assignment(self, target, value):
        if isinstance(target, ast.Tuple) and isinstance(value, ast.Call):
            if ast.unparse(value.func) == "wp.tid":
                return [ast.Assign([target], value)]
            names = [v.id for v in target.elts]
            expr = self.diff(value)
            self.active.update(names)
            lhs = ", ".join("d_" + key for key in names)
            return ast.parse(lhs + " = " + expr).body + [ast.Assign([target], value)]
        return super().assignment(target, value)


class _Freeze(ast.NodeTransformer):
    """Drop passive ledgers. Green-Ampt uses its implicit source product."""

    def visit_Expr(self, node):
        if isinstance(node.value, ast.Constant):
            return None
        if isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == "_accumulate_boundary_flux_edges":
            return None
        return self.generic_visit(node)

    def visit_If(self, node):
        if ast.unparse(node.test) in {"fold_source_mass == 1", "reduce_max_depth == 1", "control.shape[0] != 0"}:
            return None
        return self.generic_visit(node)

    def visit_Call(self, node):
        ref = ast.unparse(node.func)
        if ref in ("_green_ampt_potential_depth", "_green_ampt_dry_source_depth"):
            return ast.parse(_ZERO, mode="eval").body
        if ref in ("BED_FLOAT", "STAGE_FLOAT"):
            node.func = ast.Name("WP_FLOAT", ast.Load())
        if ref == "wp.acos":
            node.func = ast.Name("_bounded_acos", ast.Load())
        if ref == "wp.sqrt":
            node.func = ast.Name("_root", ast.Load())
        return self.generic_visit(node)


@lru_cache(maxsize=None)
def differentiated(fn, mode):
    node = _Freeze().visit(_source(fn))
    scope = dict(fn.func.__globals__)
    scope.update(_root=_root, _bounded_acos=_bounded_acos, _arc_direction=_arc_direction)
    for call in ast.walk(node):
        if not isinstance(call, ast.Call):
            continue
        key = ast.unparse(call.func)
        dep = fn.func.__globals__.get(key)
        if isinstance(dep, wp.Function):
            scope[("d_" if mode == "tangent" else "") + key] = differentiated(dep, mode)
    name = mode + "_li_" + node.name
    node.name = name
    if mode == "tangent":
        node = _Fields(node, scope, fn).transform()
    source = ast.unparse(ast.fix_missing_locations(node))
    scope["__name__"] = __name__ + "_" + mode
    exec(compile(source, inspect.getfile(fn.func), "exec"), scope)
    module = wp.get_module(scope["__name__"])
    module.options["enable_backward"] = mode == "reverse"
    if isinstance(fn, wp.Kernel):
        return wp.Kernel(scope[name], key=name, module=module, source=source)
    return wp.Function(scope[name], key=name, namespace="", module=module, source=source)


class Operation:
    """Record each native launch once. Only the accepted interval changes."""

    def __init__(self, kernel, shape, args, device, *, overwrite=None):
        self.kernel = kernel
        self.shape = shape
        self.args = args
        self.device = device
        self.overwrite = overwrite
        self.commands = {}
        self.has_dt = "dt" in inspect.signature(kernel.func).parameters

    def prepare(self, mode):
        if mode in self.commands:
            return
        inputs = list(self.args)
        kernel = self.kernel
        if mode != "forward":
            kernel = differentiated(kernel, mode)
        options = {}
        if mode == "reverse":
            if self.overwrite is not None:
                inputs[0] = self.overwrite
            options["adjoint"] = True
            options["adj_inputs"] = [a.grad if isinstance(a, wp.array) else None for a in inputs]
        elif mode == "tangent":
            inputs.extend(self.args[i].grad for i in _arguments(self.kernel))
        self.commands[mode] = wp.launch(kernel, dim=self.shape, device=self.device,
                                        inputs=inputs, record_cmd=True, **options)

    def launch(self, mode, dt, index):
        command = self.commands[mode]
        if self.has_dt:
            command.set_param_by_name("dt", dt)
        if self.kernel is forcing:
            command.set_param_by_name("step_index", index)
        command.launch()
