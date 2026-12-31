"""Instantiate only the actions that can be reached from some initial state.

plasp translates PDDL into rules that create an action for every type-correct
combination of objects:

    action(action(("switch_on", X1, X2))) :- has(X1, ...), has(X2, ...).

Most of them can never be applied, and creating them is what exhausts memory.
This module adds to each of these rules the positive preconditions the action
has in the PDDL domain, which plasp writes as separate precondition/3 rules:

    action(action(("switch_on", X1, X2))) :- has(X1, ...), has(X2, ...),
        reachable(variable(("on_board", X1, X2))), ...

reachable/1 holds for the atoms that may become true at some point. It is the
delete relaxation the Fast Downward translator also uses: atoms, once reached,
stay reached. So it may keep actions that are never applicable, but it never
removes one that is. It is defined by

- the atoms of the initial state (written here),
- the lifted atoms, for every candidate object (written by lifted_init.py),
- the add effects of reachable actions (encodings/lifted-initial-state.lp).

Negative and derived preconditions are not used; ignoring a precondition only
makes the filter weaker. Anything else that is not recognised is an error:
a missed initial atom would silently remove valid plans.
"""

import re

# action(A).  or  action(A) :- BODY.
_ACTION = re.compile(r"action\((?P<action>action\(.*?\))\)(?: :- (?P<body>.*))?\.")
# precondition(A, V, value(V, true|false)) :- action(A).
_PRECONDITION = re.compile(
    r"precondition\((?P<action>action\(.*?\)), "
    r"(?P<atom>(?P<kind>variable|derivedVariable)\(.*\)), "
    r"value\((?P=atom), (?P<value>true|false)\)\) :- action\((?P=action)\)\."
)
# initialState(V, value(V, true)).
_INITIAL_ATOM = re.compile(
    r"initialState\((?P<atom>variable\(.*\)), value\((?P=atom), true\)\)\."
)
# The closed-world rule plasp writes after the initial atoms.
_CLOSED_WORLD = "initialState(X, value(X, false)) :- variable(X), not initialState(X, value(X, true))."


def _match(pattern: re.Pattern, line: str) -> re.Match:
    match = pattern.fullmatch(line)
    if match is None:
        raise ValueError(f"unexpected rule in the output of plasp: {line}")
    return match


def add_reachability(program: str) -> str:
    """Return plasp's translation of a PDDL task with reachability conditions."""
    lines = program.splitlines()

    actions = set()
    preconditions: dict[str, list[str]] = {}
    for line in lines:
        if line.startswith("action("):
            actions.add(_match(_ACTION, line)["action"])
        elif line.startswith("precondition(action("):
            match = _match(_PRECONDITION, line)
            atoms = preconditions.setdefault(match["action"], [])
            if match["kind"] == "variable" and match["value"] == "true":
                atoms.append(match["atom"])

    if not actions:
        raise ValueError("no actions found in the output of plasp")
    unknown = preconditions.keys() - actions
    if unknown:
        raise ValueError(f"preconditions of unknown actions in the output of plasp: {sorted(unknown)}")

    result = []
    for line in lines:
        if line.startswith("action("):
            match = _match(_ACTION, line)
            conditions = [match["body"]] if match["body"] else []
            conditions += [f"reachable({atom})" for atom in preconditions.get(match["action"], [])]
            body = f" :- {', '.join(conditions)}" if conditions else ""
            line = f"action({match['action']}){body}."
        result.append(line)
        if line.startswith("initialState(") and line != _CLOSED_WORLD:
            result.append(f"reachable({_match(_INITIAL_ATOM, line)['atom']}).")
    return "\n".join(result) + "\n"
