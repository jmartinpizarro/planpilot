"""Parse the PDDL-like lifted initial-state sidecar."""

from dataclasses import dataclass
import logging
import re

logger = logging.getLogger(__name__)

# plasp gives every object of an untyped domain this type.
DEFAULT_TYPE = "object"


@dataclass(frozen=True)
class LiftedAtom:
    predicate: str
    arguments: tuple[str, ...]
    variable_types: tuple[tuple[str, str], ...]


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
        raise ValueError("unclosed parenthesis in lifted initial state")
    return expression, position + 1


def _normalise_name(name: str) -> str:
    return name.lower()


def _read_problem_objects(problem_file: str) -> tuple[str, ...]:
    expression, position = _parse_expression(_tokens(open(problem_file).read()))
    if position == 0 or not isinstance(expression, list):
        raise ValueError("problem file is not a PDDL expression")

    for section in expression[1:]:
        if isinstance(section, list) and section and section[0].lower() == ":objects":
            objects = []
            index = 1
            while index < len(section):
                name = section[index]
                if name == "-":
                    index += 2
                    continue
                objects.append(_normalise_name(name))
                index += 1
            return tuple(objects)
    raise ValueError("normal problem has no :objects section")


def _read_domain_types(domain_file: str) -> set[str] | None:
    """Return the types declared in the domain, or None if it is untyped."""
    expression, position = _parse_expression(_tokens(open(domain_file).read()))
    if position == 0 or not isinstance(expression, list):
        raise ValueError("domain file is not a PDDL expression")

    for section in expression[1:]:
        if isinstance(section, list) and section and section[0].lower() == ":types":
            return {
                _normalise_name(name)
                for name in section[1:]
                if isinstance(name, str) and name != "-"
            }
    return None


def _resolve_types(variables: dict[str, str], domain_types: set[str] | None) -> dict[str, str]:
    """Map the types written in the lifted file to the types plasp uses."""
    resolved = {}
    for variable, variable_type in variables.items():
        if domain_types is None:
            # Untyped domain: plasp puts every object in type("object").
            if variable_type != DEFAULT_TYPE:
                logger.warning(
                    "Domain is untyped: treating '?%s - %s' as '?%s - %s'.",
                    variable, variable_type, variable, DEFAULT_TYPE,
                )
            resolved[variable] = DEFAULT_TYPE
        elif variable_type == DEFAULT_TYPE or variable_type in domain_types:
            resolved[variable] = variable_type
        else:
            raise ValueError(
                f"type '{variable_type}' of lifted variable '?{variable}' "
                "is not declared in the domain"
            )
    return resolved


def _read_init_expression(lifted_file: str):
    expression, position = _parse_expression(_tokens(open(lifted_file).read()))
    if position == 0:
        raise ValueError("lifted file is empty")

    if isinstance(expression, list) and expression and expression[0].lower() == ":init":
        return expression[1:]

    if isinstance(expression, list) and expression and expression[0].lower() == "define":
        init_sections = [
            section
            for section in expression[1:]
            if isinstance(section, list)
            and section
            and section[0].lower() == ":init"
        ]
        if len(init_sections) != 1:
            raise ValueError("lifted file must contain exactly one :init section")
        return init_sections[0][1:]

    raise ValueError("lifted file must contain a :init section")


def _parse_atom(expression) -> LiftedAtom:
    if not isinstance(expression, list) or not expression:
        raise ValueError("lifted :init entries must be atoms")

    predicate = _normalise_name(expression[0])
    arguments = []
    variable_types = {}
    index = 1
    while index < len(expression):
        raw_argument = expression[index]
        argument = _normalise_name(raw_argument)
        argument_type = "object"
        if index + 2 < len(expression) and expression[index + 1] == "-":
            argument_type = _normalise_name(expression[index + 2])
            index += 2
        if argument == "-":
            raise ValueError("invalid typed argument in lifted atom")
        if argument.startswith("?"):
            argument = argument[1:]
            variable_types[argument] = argument_type
        arguments.append(argument)
        index += 1

    if not arguments:
        raise ValueError(f"lifted atom '{predicate}' has no arguments")
    return LiftedAtom(predicate, tuple(arguments), tuple(sorted(variable_types.items())))


def parse_lifted_init(
    lifted_file: str, problem_file: str, domain_file: str | None = None
) -> LiftedInit:
    objects = _read_problem_objects(problem_file)
    atoms = tuple(_parse_atom(expression) for expression in _read_init_expression(lifted_file))
    variables: dict[str, str] = {}

    for atom in atoms:
        variables.update(dict(atom.variable_types))
        for argument in atom.arguments:
            if argument.startswith("?"):
                raise ValueError("invalid variable name in lifted atom")

    # The lifted syntax uses PDDL's '?' marker for variables. After removing
    # it, variables are distinguished from object names by the normal problem.
    object_names = set(objects)
    for atom in atoms:
        for argument in atom.arguments:
            if argument not in object_names:
                variables.setdefault(argument, "object")

    if not variables:
        raise ValueError("lifted :init must contain at least one variable")

    domain_types = _read_domain_types(domain_file) if domain_file else None
    variables = _resolve_types(variables, domain_types)

    return LiftedInit(variables, atoms, objects)


def _asp_string(value: str) -> str:
    return '"' + value.replace('"', '\\"') + '"'


def _atom_rule(atom: LiftedAtom, objects: tuple[str, ...]) -> str:
    asp_variables: dict[str, str] = {}
    terms = [_asp_string(atom.predicate)]
    for argument in atom.arguments:
        if argument in objects:
            terms.append(f"constant({_asp_string(argument)})")
        else:
            asp_variable = asp_variables.setdefault(argument, f"V{len(asp_variables)}")
            terms.append(asp_variable)

    variable = "variable((%s))" % ", ".join(terms)
    body = ", ".join(
        f"assignment({_asp_string(name)}, {asp_variable})"
        for name, asp_variable in asp_variables.items()
    )
    head = f"initialState({variable}, value({variable}, true))"
    return f"{head} :- {body}." if body else f"{head}."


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
        lines.append(_atom_rule(atom, lifted.objects))

    return "\n".join(lines) + "\n"


def generate_lifted_init(
    lifted_file: str, problem_file: str, domain_file: str | None = None
) -> str:
    return to_asp(parse_lifted_init(lifted_file, problem_file, domain_file))
