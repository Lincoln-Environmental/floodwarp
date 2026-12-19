"""Specialise FloodWarp's own Warp programs for a frozen accepted step.

Warp differentiates a kernel in reverse by replaying its functions. A function
that overwrites q during this replay would linearise the *next* state. Inline
FV1's mutating cell helper, unpack grid-stride batches, and use value semantics
for local vector component writes. Use a separate module so none of this
changes the forward build or its options. Only package source is processed.
"""

import ast
from functools import lru_cache
import inspect

import warp as wp

from . import full_swe_kernels as fv1
from . import full_swe_culverts as culverts
from .hancock_tiles import TileGrid


@wp.func
def _root(x: wp.float64):
    # Warp's generic sqrt adjoint evaluates 0/0 on a dry face.
    if x == wp.float64(0.0):
        return wp.float64(0.0)
    return wp.sqrt(x)


@wp.func
def _bounded_acos(x: wp.float64):
    # A full circular barrel bypasses the segment formula. Avoid a singular
    # local derivative on that discarded branch in reverse arithmetic.
    if x <= wp.float64(-1.0):
        return wp.float64(3.141592653589793)
    if x >= wp.float64(1.0):
        return wp.float64(0.0)
    return wp.acos(x)


@wp.func
def _arc_direction(x: wp.float64, dx: wp.float64):
    if wp.abs(x) < wp.float64(1.0):
        return -dx / wp.sqrt(wp.float64(1.0) - x*x)
    return wp.float64(0.0)


def _source(fn):
    node = ast.parse(inspect.getsource(fn.func)).body[0]
    node.decorator_list = []
    if fn.func.__module__ == fv1.__name__ and isinstance(fn, wp.Kernel):
        inner = _source(getattr(fv1, node.name.removeprefix("grid_") + "_at"))
        setup = "k = wp.tid()"
        if node.name in ("grid_draining", "update"):
            setup += "\nsize = cell_size(metrics, k, nx, dx, dy)\ndx = size[0]\ndy = size[1]"
        if node.name == "limit_faces":
            setup += "\nwidth = face_span(metrics, k, nx, axis, width)"
        node.body = ast.parse(setup).body + inner.body
        if node.name == "apply_sources":
            node.body.pop()  # The receipt is not part of this kernel's API.
    if node.name == "primitive_contact":
        # At equal stationary wet states the forward uses an algebraic
        # shortcut. Its smooth extension is the general HLL expression.
        guard = node.body[1]
        if not isinstance(guard, ast.If) or "left[0] == right[0]" not in ast.unparse(guard.test):
            raise RuntimeError("Review the changed contact flux before differentiating it")
        node.body.pop(1)
    if node.name == "accept_faces":
        # The forward ledger skips adding zero. The derivative of the
        # signed volume increment need not vanish at a stationary wet face.
        guards = [stmt for stmt in ast.walk(node) if isinstance(stmt, ast.If)
                  and ast.unparse(stmt.test) ==
                  "first_flux[0] == wp.float64(0.0) and last_flux[0] == wp.float64(0.0)"]
        if len(guards) != 1 or ast.unparse(guards[0].body[0]) != "continue":
            raise RuntimeError("Review changed zero-flux ledger before differentiating")
        guards[0].test = ast.Constant(False)
    if node.name == "trace":
        # Zero wet velocity is a fast path for the same velocity formula.
        for guard in node.body:
            if isinstance(guard, ast.If) and ast.unparse(guard.test).startswith("q[0] > dry and"):
                guard.test = guard.test.values[0]
    return node


class _SingleThread(ast.NodeTransformer):
    def visit_For(self, node):
        if (ast.unparse(node.target) == "i" and
                ast.unparse(node.iter) == "range(offsets[slot], offsets[slot + 1])"):
            return self.generic_visit(node)
        if ast.unparse(node.target) != "thread":
            raise NotImplementedError("Unexpected SWE loop")
        return ast.parse("thread = wp.tid()").body + [self.visit(v) for v in node.body]

    def visit_Continue(self, node):
        return ast.Return()

    def visit_AugAssign(self, node):
        if isinstance(node.target, ast.Subscript) and ast.unparse(node.target.value) in {"v", "state"}:
            return self.visit_Assign(ast.Assign([node.target], ast.BinOp(node.target, node.op, node.value)))
        return self.generic_visit(node)

    def visit_Assign(self, node):
        target = node.targets[0]
        if isinstance(target, ast.Subscript) and ast.unparse(target.value) in {"result", "ghost", "state", "v"}:
            components = []
            for i in range(3):
                if i == target.slice.value:
                    components.append(node.value)
                else:
                    components.append(ast.Subscript(target.value, ast.Constant(i), ast.Load()))
            return ast.Assign([target.value], ast.Call(ast.parse("wp.vec3d", mode="eval").body, components, []))

        if ast.unparse(node.targets[0]) == "span":
            return None
        return self.generic_visit(node)

    def visit_If(self, node):
        # A research FV1 Riemann solver is outside this derivative contract.
        if ast.unparse(node.test) == "flux_mode < 4":
            node.orelse = []
        return self.generic_visit(node)


def _compile(fn, mode, tiled):
    node = _SingleThread().visit(_source(fn))
    kernel = isinstance(fn, wp.Kernel)
    family = fn.func.__module__.split(".")[-1]
    name = mode + "_" + family + "_" + node.name
    scope = dict(fn.func.__globals__)
    scope.update(_root=_root, _bounded_acos=_bounded_acos, _arc_direction=_arc_direction)
    if tiled:
        name += "_tiled"
        scope["TileGrid"] = TileGrid
    # These predicates only govern the accepted schedule and diagnostics.
    # The controls and primal hydraulic state remain identical.
    for call in ast.walk(node):
        if not isinstance(call, ast.Call):
            continue
        ref = ast.unparse(call.func)
        dep = fn.func.__globals__.get(ref)
        if ref == "wp.acos":
            call.func = ast.Name("_bounded_acos", ast.Load())
        if ref == "wp.sqrt" and node.name != "primitive_contact32":
            call.func = ast.Name("_root", ast.Load())
        if isinstance(dep, wp.Function) and ref not in {
            "cell_size", "increments", "face_span", "normal_spacing", "indices", "neighbor", "scheduled_index", "predictor_cfl", "cfl_atomic_min", "cfl_atomic_max"
        }:
            scope[("d_" if mode == "tangent" else "") + ref] = _specialise(dep, mode)
    node.name = name
    for arg in node.args.args:
        if arg.arg == "work":
            layout = "TileGrid" if tiled else "wp.array(dtype=wp.int32)"
            arg.annotation = ast.parse(layout, mode="eval").body
    if mode == "tangent":
        node = _Direction(node, scope, fn).transform()
    source = ast.unparse(ast.fix_missing_locations(node))
    # Keep a private namespace for nested Warp functions. Only definitions
    # constructed from installed solver kernels are compiled here.
    scope["__name__"] = __name__ + "_" + mode
    exec(compile(source, inspect.getfile(fn.func), "exec"), scope)
    module = wp.get_module(scope["__name__"])
    module.options["enable_vector_component_overwrites"] = True
    module.options["enable_backward"] = mode == "reverse"
    if kernel:
        return wp.Kernel(scope[name], key=name, module=module, source=source)
    return wp.Function(scope[name], key=name, namespace="", module=module, source=source,
                       defaults={} if mode == "tangent" else {k: p.default for k, p in inspect.signature(fn.func).parameters.items()
                                 if p.default is not inspect.Parameter.empty})


@lru_cache(maxsize=None)
def _specialise(fn, mode, tiled=False):
    return _compile(fn, mode, tiled)


def derivative_kernel(fn, mode, *, tiled=False):
    return _specialise(fn, mode, tiled)


@wp.func
def _root_direction(x: wp.float64, dx: wp.float64):
    if x > wp.float64(0.0):
        return wp.float64(0.5) * dx / wp.sqrt(x)
    return wp.float64(0.0)


@wp.func
def _norm_direction(v: wp.vec2d, dv: wp.vec2d):
    norm = wp.length(v)
    if norm > wp.float64(0.0):
        return wp.dot(v, dv) / norm
    return wp.float64(0.0)


_FIXED = {"areas", "metrics", "bed", "schedule", "times", "rain_sum", "maximum", "inflow", "outflow", "step_scale",
          "old", "records"}


def _active_arguments(fn):
    args = inspect.signature(fn.func, eval_str=True).parameters
    for i, (key, arg) in enumerate(args.items()):
        if isinstance(arg.annotation, wp.array):
            if fn is culverts.exchange and key == "previous":
                continue  # The pre-step maximum never enters the exchange.
            if fn is culverts.exchange and key == "records":
                yield i  # Column zero supplies the signed accepted discharge.
            elif key == "openings" or (key not in _FIXED and arg.annotation.dtype in
                                     (wp.float64, wp.vec2d, wp.vec3d, wp.vec4d)):
                yield i
        elif isinstance(fn, wp.Function) and arg.annotation in (wp.float64, wp.float32, wp.vec2d,
                                                               wp.vec3d, wp.vec4d, wp.vec2f, wp.vec3f):
            yield i


@lru_cache(maxsize=None)
def tangent_arguments(fn):
    return tuple(_active_arguments(fn))


_ZERO = "wp.float64(0.0)"


class _Direction:
    """Forward differentiation of the finite arithmetic used by these stages.

    Keep the primal locals for control flow and product rules. Array writes
    target the direction only, immediately *before* the real stage runs.
    Integer work lists, topology, time selection and diagnostics are passive.
    Unknown arithmetic must fail during specialisation.
    """

    def __init__(self, node, scope, fn):
        self.node = node
        self.scope = scope
        self.original = fn.func.__globals__
        self.indices = tangent_arguments(fn)
        self.active = set()
        self.arrays = {a.arg for a in node.args.args if isinstance(a.annotation, ast.Call)}
        scope.update(_root_direction=_root_direction, _norm_direction=_norm_direction)

    def transform(self):
        node = self.node
        node.args.defaults = []
        for i in self.indices:
            a = node.args.args[i]
            self.active.add(a.arg)
            node.args.args.append(ast.arg("d_" + a.arg, a.annotation))
        node.body = self.block(node.body)
        return node

    def diff(self, expr):
        p = ast.unparse
        if isinstance(expr, ast.Name):
            return "d_" + expr.id if expr.id in self.active else None
        if isinstance(expr, ast.Attribute) and p(expr.value) == "p" and "p" in self.active:
            return "d_p." + expr.attr
        if isinstance(expr, (ast.Constant, ast.BoolOp, ast.Compare, ast.Attribute)):
            return None
        if isinstance(expr, ast.IfExp):
            a, b = self.diff(expr.body), self.diff(expr.orelse)
            if a or b:
                return f"(({a or _ZERO}) if {p(expr.test)} else ({b or _ZERO}))"
            return None
        if isinstance(expr, ast.Subscript):
            if p(expr.value) == "step_scale":
                return "wp.vec2d(wp.float64(0.0))"
            value = self.diff(expr.value)
            return f"({value})[{p(expr.slice)}]" if value else None
        if isinstance(expr, ast.UnaryOp):
            value = self.diff(expr.operand)
            if not value or isinstance(expr.op, ast.Not):
                return None
            if isinstance(expr.op, ast.USub):
                return f"(-({value}))"
        if isinstance(expr, ast.BinOp):
            l, r = p(expr.left), p(expr.right)
            dl, dr = self.diff(expr.left), self.diff(expr.right)
            if not dl and not dr:
                return None
            if isinstance(expr.op, ast.Add):
                return f"(({dl}) + ({dr}))" if dl and dr else dl or dr
            if isinstance(expr.op, ast.Sub):
                if not dr:
                    return dl
                return f"(({dl}) - ({dr}))" if dl else f"(-({dr}))"
            if isinstance(expr.op, ast.Mult):
                terms = []
                if dl:
                    terms.append(f"({dl}) * ({r})")
                if dr:
                    terms.append(f"({l}) * ({dr})")
                return "(" + " + ".join(terms) + ")"
            if isinstance(expr.op, ast.Div):
                if not dr:
                    return f"(({dl}) / ({r}))"
                correction = f"({p(expr)}) * ({dr})"
                return f"(({dl or ''} - {correction}) / ({r}))"
        if isinstance(expr, ast.Call):
            key = p(expr.func)
            args = list(map(p, expr.args))
            if key in ("int", "bool", "wp.tid", "wp.isfinite", "wp.uint8", "wp.vec2i", "wp.atomic_add",
                       "cell_size", "increments", "face_span", "normal_spacing", "wp.sign", "scheduled_index", "indices", "neighbor", "range"):
                return None
            if key == "wp.where":
                dl = self.diff(expr.args[1])
                dr = self.diff(expr.args[2])
                if not dl and not dr:
                    return None
                return f"wp.where({args[0]}, {dl or _ZERO}, {dr or _ZERO})"
            if key in ("wp.float64", "WP_FLOAT", "wp.float32", "wp.vec2f", "wp.vec3f",
                       "wp.vec2d", "wp.vec3d", "wp.vec4d"):
                zero = "wp.float32(0.0)" if key.endswith("f") else _ZERO
                return key + "(" + ", ".join(self.diff(a) or zero for a in expr.args) + ")"
            if key == "wp.clamp":
                x, low, high = args
                dx, left, right = [self.diff(arg) or _ZERO for arg in expr.args]
                return (f"wp.where(({x}) < ({low}), {left}, "
                        f"wp.where(({x}) > ({high}), {right}, {dx}))")
            if key in ("wp.min", "wp.max"):
                dl, dr = self.diff(expr.args[0]), self.diff(expr.args[1])
                if not dl and not dr:
                    return None
                cmp = "<" if key == "wp.min" else ">"
                return f"wp.where(({args[0]}) {cmp} ({args[1]}), {dl or _ZERO}, {dr or _ZERO})"
            if key in ("_root", "_bounded_acos", "wp.sqrt", "wp.abs", "wp.length", "wp.pow", "wp.exp", "wp.log"):
                x = args[0]
                dx = self.diff(expr.args[0])
                if not dx:
                    return None
                if key == "wp.pow":
                    typ = "wp.float32" if "wp.float32" in args[1] else "wp.float64"
                    return f"(({args[1]}) * wp.pow({x}, ({args[1]}) - {typ}(1.0)) * ({dx}))"
                return {"_root": f"_root_direction({x}, {dx})",
                        "_bounded_acos": f"_arc_direction({x}, {dx})",
                        "wp.sqrt": f"(wp.float32(0.5) * ({dx}) / wp.sqrt({x}))",
                        "wp.abs": f"(wp.sign({x}) * ({dx}))",
                        "wp.length": f"_norm_direction({x}, {dx})",
                        "wp.exp": f"(wp.exp({x}) * ({dx}))",
                        "wp.log": f"(({dx}) / ({x}))"}[key]
            dep = self.original.get(key)
            if isinstance(dep, wp.Function):
                for param in list(inspect.signature(dep.func).parameters.values())[len(args):]:
                    if param.default is inspect.Parameter.empty:
                        raise ValueError("Unbound hydraulic argument " + param.name)
                    args.append(repr(param.default))
                for i in tangent_arguments(dep):
                    args.append(self.diff(expr.args[i]) or _ZERO)
                return "d_" + key + "(" + ", ".join(args) + ")"
        raise NotImplementedError("Missing hydraulic tangent rule for " + p(expr))

    def assignment(self, target, value):
        if isinstance(target, ast.Tuple):
            out = []
            for dst, src in zip(target.elts, value.elts, strict=True):
                out.extend(self.assignment(dst, src))
            return out
        name = ast.unparse(target)
        if isinstance(target, ast.Subscript) and ast.unparse(target.value) in self.arrays:
            if ast.unparse(target.value) not in self.active:
                return []
            return ast.parse("d_" + name + " = " + (self.diff(value) or _ZERO)).body
        result = []
        d = self.diff(value)
        if d or name in self.active:
            result.extend(ast.parse("d_" + name + " = " + (d or _ZERO)).body)
            self.active.add(name)
        result.append(ast.Assign([target], value))
        return result

    def block(self, statements):
        result = []
        for stmt in statements:
            if isinstance(stmt, ast.If):
                body, other = self.block(stmt.body), self.block(stmt.orelse)
                if body or other:
                    result.append(ast.If(stmt.test, body or [ast.Pass()], other))
            elif isinstance(stmt, ast.For):
                result.append(ast.For(stmt.target, stmt.iter, self.block(stmt.body), []))
            elif isinstance(stmt, ast.While):
                result.append(ast.While(stmt.test, self.block(stmt.body), []))
            elif isinstance(stmt, ast.Assign):
                result.extend(self.assignment(stmt.targets[0], stmt.value))
            elif isinstance(stmt, ast.AugAssign):
                result.extend(self.assignment(stmt.target, ast.BinOp(stmt.target, stmt.op, stmt.value)))
            elif isinstance(stmt, ast.Return):
                if stmt.value:
                    result.extend(ast.parse("return " + (self.diff(stmt.value) or _ZERO)).body)
                else:
                    result.append(stmt)
            elif isinstance(stmt, ast.Expr):
                if isinstance(stmt.value, ast.Call) and ast.unparse(stmt.value.func) in ("predict_cell", "sample_stage", "solve_face"):
                    result.extend(ast.parse(self.diff(stmt.value)).body)
                elif isinstance(stmt.value, ast.Call) and ast.unparse(stmt.value.func) not in {
                        "wp.atomic_add", "wp.atomic_min", "wp.atomic_max", "predictor_cfl",
                        "cfl_atomic_min", "cfl_atomic_max"}:
                    raise NotImplementedError(ast.unparse(stmt))
            else:
                raise NotImplementedError(ast.unparse(stmt))
        return result
