%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Lifted initial-state semantics.
%
% lifted_init.py provides the lifted variables, their types and one
% initialState/2 rule per lifted atom. The normal plasp output provides the
% object and action vocabulary and the temporal encoding consumes initialState/2.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

% Objects a lifted variable may take. lifted_init.py writes the most specific
% type the variable needs, in plasp's vocabulary type("..."). plasp emits the
% type hierarchy as inherits/2 and closes has/2 over it,
%   has(X, type(T2)) :- has(X, type(T1)), inherits(type(T1), type(T2)).
% so a "container" variable also ranges over every shot and shaker. The second
% rule covers "object" in domains where plasp does not emit has(_, type("object")).
candidate(Variable, Object) :-
    lifted_variable_type(Variable, Type),
    has(Object, Type).
candidate(Variable, Object) :-
    lifted_variable_type(Variable, type("object")),
    constant(Object).

% Choose one object for every lifted variable. The body is needed: without it
% the cardinality would count assignments of all variables together and only
% one variable would be assigned.
1 { assignment(Variable, Object) : candidate(Variable, Object) } 1 :-
    lifted_variable(Variable).

% Discard assignments that ground a lifted atom into a state variable plasp
% does not declare, e.g. an object of the wrong type in an argument whose
% variable type could not be inferred. Without this, such an atom would have no
% effect and the variable would be left free.
:- initialState(Variable, value(Variable, true)), not variable(Variable).

% Atoms that may become true from some initial state, ignoring delete effects.
% The base cases are the initial atoms (reachability.py) and the lifted atoms
% for every candidate (lifted_init.py). The action/1 rules require their
% positive preconditions to be reachable, so only useful actions are created.
reachable(Variable) :-
    action(Action),
    postcondition(Action, Effect, Variable, value(Variable, true)).

#show assignment/2.
