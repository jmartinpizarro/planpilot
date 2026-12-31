"""Parse the PDDL-like lifted initial-state sidecar."""

from dataclasses import dataclass
import logging
import re

logger = logging.getLogger(__name__)

# plasp gives every object of an untyped domain this type.
DEFAULT_TYPE = "object"


@dataclass(frozen=True)
class Argument:
    name: str
    is_variable: bool


@dataclass(frozen=True)
class LiftedAtom:
    predicate: str
    arguments: tuple[Argument, ...]
    # Types written explicitly in this atom (?x - type), by variable name.
    explicit_types: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Domain:
    # Parents of every declared type (None when the domain declares no :types).
    # Every type ends in "object", the root of the hierarchy.
    types: dict[str, set[str]] | None
    constants: tuple[str, ...]
    # Parameter types of every predicate, by predicate name.
    predicates: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class LiftedInit:
    variables: dict[str, str]
    atoms: tuple[LiftedAtom, ...]
    objects: tuple[str, ...]


def _strip_comments(text: str) -> str:
    return re.sub(r";[^\n]*", "", text)


def _tokens(text: str) -> list[str]:
    return re.findall(r"\(|\)|[^\s()]+", _strip_comments(text))


def _parse_expression(tokens: list[str], position: int = 0):
    if tokens[position] != "(":
        return tokens[position], position + 1

    expression = []
    position += 1
    while position < len(tokens) and tokens[position] != ")":
        child, position = _parse_expression(tokens, position)
        expression.append(child)
    if position == len(tokens):
        raise ValueError("unclosed parenthesis in PDDL file")
    return expression, position + 1


def _normalise_name(name: str) -> str:
    return name.lower()


def _read_pddl(file_name: str) -> list:
    with open(file_name) as pddl_file:
        tokens = _tokens(pddl_file.read())
    if not tokens:
        raise ValueError(f"'{file_name}' is empty")
    expression, _ = _parse_expression(tokens)
    if not isinstance(expression, list):
        raise ValueError(f"'{file_name}' is not a PDDL expression")
    return expression


def _is_section(expression, name: str) -> bool:
    return (
        isinstance(expression, list)
        and bool(expression)
        and isinstance(expression[0], str)
        and expression[0].lower() == name
    )


def _section(expression: list, name: str):
    """Return the items of the (name ...) section, or None if it is missing."""
    for section in expression[1:]:
        if _is_section(section, name):
            return section[1:]
    return None


def _parse_typed_list(items: list) -> list[tuple[str, str]]:
    """Parse 'a b - t c' into [(a, t), (b, t), (c, object)]."""
    typed = []
    pending = []
    index = 0
    while index < len(items):
        item = items[index]
        if item == "-":
            if index + 1 == len(items):
                raise ValueError("'-' without a type in typed list")
            item_type = items[index + 1]
            # (either t1 t2) cannot be expressed as one plasp type.
            item_type = DEFAULT_TYPE if isinstance(item_type, list) else _normalise_name(item_type)
            typed.extend((name, item_type) for name in pending)
            pending = []
            index += 2
            continue
        if isinstance(item, list):
            raise ValueError(f"unexpected expression {item} in typed list")
        pending.append(_normalise_name(item))
        index += 1
    typed.extend((name, DEFAULT_TYPE) for name in pending)
    return typed


def _read_domain(domain_file: str) -> Domain:
    expression = _read_pddl(domain_file)

    types = None
    type_items = _section(expression, ":types")
    if type_items is not None:
        types = {DEFAULT_TYPE: set()}
        for name, parent in _parse_typed_list(type_items):
            types.setdefault(parent, set() if parent == DEFAULT_TYPE else {DEFAULT_TYPE})
            if name != DEFAULT_TYPE:
                types.setdefault(name, set()).add(parent)

    constant_items = _section(expression, ":constants") or []
    constants = tuple(name for name, _ in _parse_typed_list(constant_items))

    predicates = {}
    for predicate in _section(expression, ":predicates") or []:
        if not isinstance(predicate, list) or not predicate:
            raise ValueError("invalid :predicates section in domain")
        name = _normalise_name(predicate[0])
        predicates[name] = tuple(t for _, t in _parse_typed_list(predicate[1:]))

    return Domain(types, constants, predicates)


def _read_problem_objects(problem_file: str) -> tuple[str, ...]:
    objects = _section(_read_pddl(problem_file), ":objects")
    if objects is None:
        raise ValueError("normal problem has no :objects section")
    return tuple(name for name, _ in _parse_typed_list(objects))


def _read_init_expression(lifted_file: str):
    expression = _read_pddl(lifted_file)
    head = expression[0].lower() if expression and isinstance(expression[0], str) else None

    if head == ":init":
        return expression[1:]

    if head == "define":
        init_sections = [
            section
            for section in expression[1:]
            if _is_section(section, ":init")
        ]
        if len(init_sections) != 1:
            raise ValueError("lifted file must contain exactly one :init section")
        return init_sections[0][1:]

    raise ValueError("lifted file must contain a :init section")


def _parse_atom(expression) -> LiftedAtom:
    if not isinstance(expression, list) or not expression or isinstance(expression[0], list):
        raise ValueError(f"lifted :init entries must be atoms, got {expression}")

    predicate = _normalise_name(expression[0])
    if predicate == "not":
        raise ValueError(
            f"negative literals are not supported in the lifted :init ({expression}): "
            "every atom that is not listed is already false"
        )

    arguments = []
    explicit_types = {}
    index = 1
    while index < len(expression):
        raw_argument = expression[index]
        if isinstance(raw_argument, list) or raw_argument == "-":
            raise ValueError(f"invalid argument in lifted atom {expression}")

        argument_type = None
        if index + 1 < len(expression) and expression[index + 1] == "-":
            if index + 2 == len(expression) or isinstance(expression[index + 2], list):
                raise ValueError(f"'-' without a type in lifted atom {expression}")
            argument_type = _normalise_name(expression[index + 2])
            index += 2

        name = _normalise_name(raw_argument)
        if name.startswith("?"):
            name = name[1:]
            if not name or name.startswith("?"):
                raise ValueError(f"invalid variable name '{raw_argument}' in lifted atom")
            if argument_type is not None:
                if explicit_types.get(name, argument_type) != argument_type:
                    raise ValueError(f"variable '?{name}' has two types in lifted atom {expression}")
                explicit_types[name] = argument_type
            arguments.append(Argument(name, True))
        else:
            if argument_type is not None:
                raise ValueError(f"object '{raw_argument}' cannot be typed in lifted atom {expression}")
            arguments.append(Argument(name, False))
        index += 1

    return LiftedAtom(predicate, tuple(arguments), tuple(sorted(explicit_types.items())))


def _check_atom(atom: LiftedAtom, objects: set[str], domain: Domain | None) -> None:
    for argument in atom.arguments:
        if not argument.is_variable and argument.name not in objects:
            raise ValueError(
                f"'{argument.name}' in lifted atom '{atom.predicate}' is neither an object "
                "of the problem nor a constant of the domain (variables need a leading '?')"
            )

    if domain is None:
        return
    if atom.predicate not in domain.predicates:
        raise ValueError(f"predicate '{atom.predicate}' is not declared in the domain")
    expected = len(domain.predicates[atom.predicate])
    if len(atom.arguments) != expected:
        raise ValueError(
            f"predicate '{atom.predicate}' takes {expected} arguments, "
            f"but the lifted atom has {len(atom.arguments)}"
        )


def _supertypes(type_name: str, types: dict[str, set[str]]) -> set[str]:
    """Return type_name and every type it inherits from."""
    result = set()
    pending = [type_name]
    while pending:
        current = pending.pop()
        if current not in result:
            result.add(current)
            pending.extend(types.get(current, ()))
    return result


def _most_specific_type(variable: str, required: list[str], types: dict[str, set[str]]) -> str:
    """Return the required type that is a subtype of every other required type.

    With single inheritance this is the meet of the required types in the
    hierarchy, e.g. container and shaker give shaker. plasp closes has/2 over
    inherits/2, so has(X, type("container")) also holds for every shaker and the
    variable only needs the most specific type.
    """
    for candidate in required:
        if all(other in _supertypes(candidate, types) for other in required):
            return candidate
    raise ValueError(
        f"lifted variable '?{variable}' needs incompatible types "
        + ", ".join(f"'{t}'" for t in sorted(set(required)))
        + ": no object can have all of them"
    )


def _collect_variable_types(atoms: tuple[LiftedAtom, ...], domain: Domain | None) -> dict[str, str]:
    """Give every variable its most specific type in the domain's hierarchy.

    The types a variable must have are the ones written explicitly (?x - type)
    and the parameter types of every predicate position it appears in.
    """
    types = domain.types if domain else None
    required: dict[str, list[str]] = {}
    explicit: dict[str, str] = {}

    for atom in atoms:
        for name, variable_type in atom.explicit_types:
            if explicit.get(name, variable_type) != variable_type:
                raise ValueError(
                    f"variable '?{name}' is declared with types "
                    f"'{explicit[name]}' and '{variable_type}'"
                )
            explicit[name] = variable_type

        parameter_types = domain.predicates.get(atom.predicate) if domain else None
        for position, argument in enumerate(atom.arguments):
            if not argument.is_variable:
                continue
            variable_types = required.setdefault(argument.name, [])
            if parameter_types:
                variable_types.append(parameter_types[position])

    if types is None:
        # Untyped domain (or no domain): plasp puts every object in type("object").
        for name, variable_type in explicit.items():
            if variable_type != DEFAULT_TYPE:
                logger.warning(
                    "Domain is untyped: treating '?%s - %s' as '?%s - %s'.",
                    name, variable_type, name, DEFAULT_TYPE,
                )
        return {name: DEFAULT_TYPE for name in required}

    variables = {}
    for name, variable_types in required.items():
        if name in explicit:
            variable_types = [explicit[name]] + variable_types
        for variable_type in variable_types:
            if variable_type not in types:
                raise ValueError(
                    f"type '{variable_type}' of lifted variable '?{name}' "
                    "is not declared in the domain"
                )
        variables[name] = (
            _most_specific_type(name, variable_types, types) if variable_types else DEFAULT_TYPE
        )
        if name in explicit and variables[name] != explicit[name]:
            logger.info(
                "Lifted variable '?%s - %s' narrowed to its predicates' type '%s'.",
                name, explicit[name], variables[name],
            )
    return variables


def parse_lifted_init(
    lifted_file: str, problem_file: str, domain_file: str | None = None
) -> LiftedInit:
    domain = _read_domain(domain_file) if domain_file else None
    objects = _read_problem_objects(problem_file)
    if domain:
        objects += tuple(c for c in domain.constants if c not in objects)

    atoms = tuple(_parse_atom(expression) for expression in _read_init_expression(lifted_file))
    object_names = set(objects)
    for atom in atoms:
        _check_atom(atom, object_names, domain)

    variables = _collect_variable_types(atoms, domain)
    if not variables:
        raise ValueError("lifted :init must contain at least one variable")

    return LiftedInit(variables, atoms, objects)


def _asp_string(value: str) -> str:
    return '"' + value.replace('"', '\\"') + '"'


def _atom_rules(atom: LiftedAtom) -> list[str]:
    """Return the initialState/2 rule of a lifted atom and its reachable/1 rule.

    The initial state has the atom for the assigned objects only; reachable/1
    has it for every candidate, so no initial state is lost (reachability.py).
    """
    asp_variables: dict[str, str] = {}
    terms = [_asp_string(atom.predicate)]
    for argument in atom.arguments:
        if argument.is_variable:
            terms.append(asp_variables.setdefault(argument.name, f"V{len(asp_variables)}"))
        else:
            terms.append(f"constant({_asp_string(argument.name)})")

    # plasp writes nullary atoms without a tuple: variable("handempty").
    variable = f"variable({terms[0]})" if len(terms) == 1 else "variable((%s))" % ", ".join(terms)

    def rule(head: str, binding: str) -> str:
        body = ", ".join(
            f"{binding}({_asp_string(name)}, {asp_variable})"
            for name, asp_variable in asp_variables.items()
        )
        return f"{head} :- {body}." if body else f"{head}."

    return [
        rule(f"initialState({variable}, value({variable}, true))", "assignment"),
        rule(f"reachable({variable})", "candidate"),
    ]


def to_asp(lifted: LiftedInit) -> str:
    lines = ["% lifted initial state instance"]
    for variable in sorted(lifted.variables):
        lines.append(f"lifted_variable({_asp_string(variable)}).")
        lines.append(
            "lifted_variable_type(%s, type(%s))."
            % (_asp_string(variable), _asp_string(lifted.variables[variable]))
        )

    # One rule per lifted atom: the head is the grounded plasp variable and the
    # body binds each lifted variable through assignment/2. This works for any
    # arity and avoids reifying atoms and arguments as facts.
    for atom in lifted.atoms:
        lines.extend(_atom_rules(atom))

    return "\n".join(lines) + "\n"


def generate_lifted_init(
    lifted_file: str, problem_file: str, domain_file: str | None = None
) -> str:
    return to_asp(parse_lifted_init(lifted_file, problem_file, domain_file))
