"""Parse the PDDL-like lifted initial-state sidecar."""

from dataclasses import dataclass
import re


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


def parse_lifted_init(lifted_file: str, problem_file: str) -> LiftedInit:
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

    return LiftedInit(variables, atoms, objects)


def _asp_string(value: str) -> str:
    return '"' + value.replace('"', '\\"') + '"'


def to_asp(lifted: LiftedInit) -> str:
    lines = ["% lifted initial state instance"]
    for variable in sorted(lifted.variables):
        lines.append(f"lifted_variable({_asp_string(variable)}).")
        lines.append(
            "lifted_variable_type(%s, %s)."
            % (_asp_string(variable), _asp_string(lifted.variables[variable]))
        )
        for obj in lifted.objects:
            lines.append(
                f"lifted_candidate({_asp_string(variable)}, constant({_asp_string(obj)}))."
            )

    for atom_id, atom in enumerate(lifted.atoms):
        lines.append(f"lifted_atom({atom_id}, {_asp_string(atom.predicate)}).")
        lines.append(f"lifted_atom_arity({atom_id}, {len(atom.arguments)}).")
        for position, argument in enumerate(atom.arguments, start=1):
            kind = "variable" if argument not in lifted.objects else "object"
            lines.append(
                "lifted_argument(%d, %d, %s, %s)."
                % (atom_id, position, kind, _asp_string(argument))
            )

    return "\n".join(lines) + "\n"


def generate_lifted_init(lifted_file: str, problem_file: str) -> str:
    return to_asp(parse_lifted_init(lifted_file, problem_file))
