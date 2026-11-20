from quadcoil.wrapper import get_quantity

_OBJ_OK = ('quadratic', 'linear', 'linear_slack', 'quadratic_slack')
_LIN_OK = ('linear', 'linear_slack')
_QUAD_OK = ('quadratic', 'quadratic_slack')


def problem_has_slack(objective_name, constraint_name):
    """True if any objective or constraint quantity is ``*_slack``."""
    if isinstance(objective_name, str):
        obj_names = (objective_name,)
    else:
        obj_names = tuple(objective_name or ())
    if isinstance(constraint_name, str):
        cons_names = (constraint_name,)
    else:
        cons_names = tuple(constraint_name or ())
    try:
        types = [
            get_quantity(n).convexity_type
            for n in obj_names + cons_names
        ]
    except ValueError:
        return False
    return any(t in ('linear_slack', 'quadratic_slack') for t in types)


def classify_problem(
    objective_name,
    constraint_name,
    constraint_type,
):
    r'''
    Classify a QUADCOIL problem into a special solvable class, or ``None``.

    Detection order
    ---------------
    1. ``'qcqp_one'`` — single quadratic objective, exactly one scalar
       quadratic ``'<='`` constraint (no slack).
    2. ``'qp'`` — every objective term is linear/quadratic or ``*_slack``;
       at least one constraint; every constraint is linear / ``linear_slack``
       with type ``'<='`` or ``'>='``.
    3. ``'socp'`` — same objective gate; each constraint is linear /
       ``linear_slack`` (``<=`` / ``>=``) or quadratic / ``quadratic_slack``
       (``<=`` only); at least one quadratic / ``quadratic_slack``.

    Does not inspect ``smoothing`` or ``merge_constraints``; special
    detection overrides those settings (``smoothing='slack'`` when any
    ``*_slack`` quantity is present, else ``None``).
    '''
    # ── Normalise names / types to tuples ────────────────────────────────
    if isinstance(objective_name, str):
        obj_names = (objective_name,)
    elif isinstance(objective_name, (tuple, list)):
        obj_names = tuple(objective_name)
    else:
        return None

    if isinstance(constraint_name, str):
        cons_names = (constraint_name,)
    elif isinstance(constraint_name, (tuple, list)):
        cons_names = tuple(constraint_name)
    else:
        return None

    if isinstance(constraint_type, str):
        cons_types = (constraint_type,)
    elif isinstance(constraint_type, (tuple, list)):
        cons_types = tuple(constraint_type)
    else:
        return None

    if len(cons_names) != len(cons_types):
        return None

    try:
        objs = [get_quantity(n) for n in obj_names]
        cons = [get_quantity(n) for n in cons_names] if cons_names else []
    except ValueError:
        return None

    # ── qcqp_one (no slack) ──────────────────────────────────────────────
    if (
        len(obj_names) == 1
        and objs[0].convexity_type == 'quadratic'
        and len(cons_names) == 1
        and cons_types[0] == '<='
        and cons[0].convexity_type == 'quadratic'
    ):
        return 'qcqp_one'

    # ── Shared convexity gate for qp / socp ──────────────────────────────
    if len(cons_names) == 0:
        return None
    if any(o.convexity_type not in _OBJ_OK for o in objs):
        return None

    # ── qp: only linear / linear_slack inequalities ──────────────────────
    if (
        all(c.convexity_type in _LIN_OK for c in cons)
        and all(t in ('<=', '>=') for t in cons_types)
    ):
        return 'qp'

    # ── socp: linear/_slack plus at least one quadratic/_slack ───────────
    has_quadratic = False
    for c, t in zip(cons, cons_types):
        ct = c.convexity_type
        if ct in _LIN_OK:
            if t not in ('<=', '>='):
                return None
        elif ct in _QUAD_OK:
            if t != '<=':
                return None
            has_quadratic = True
        else:
            return None
    if has_quadratic:
        return 'socp'
    return None
