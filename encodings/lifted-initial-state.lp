%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Lifted initial-state semantics.
%
% lifted_init.py provides the instance facts. The normal plasp output provides
% the object and action vocabulary and the temporal encoding consumes
% initialState/2.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Choose one object for every lifted variable.
1 { assignment(Variable, Object) : lifted_candidate(Variable, Object) } 1 :-
    lifted_variable(Variable).

% Ground arguments of lifted atoms.
grounded_argument(Atom, Position, Object) :-
    lifted_argument(Atom, Position, variable, Variable),
    assignment(Variable, Object).
grounded_argument(Atom, Position, constant(Name)) :-
    lifted_argument(Atom, Position, object, Name).

% Convert unary and binary lifted atoms to plasp's initialState vocabulary.
initialState(
    variable((Predicate, Object)),
    value(variable((Predicate, Object)), true)
) :-
    lifted_atom(Atom, Predicate),
    lifted_atom_arity(Atom, 1),
    grounded_argument(Atom, 1, Object).

initialState(
    variable((Predicate, Object1, Object2)),
    value(variable((Predicate, Object1, Object2)), true)
) :-
    lifted_atom(Atom, Predicate),
    lifted_atom_arity(Atom, 2),
    grounded_argument(Atom, 1, Object1),
    grounded_argument(Atom, 2, Object2).

#show assignment/2.
