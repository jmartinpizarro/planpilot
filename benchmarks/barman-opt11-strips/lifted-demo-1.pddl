; The shaker already holds ingredient1. shot1 holds the other ingredient of
; cocktail1, which the lifted file leaves unknown: (contains shot1 ?i).
; Goal: cocktail1 served in shot2.
(define (problem barman-lifted-demo-1)
 (:domain barman)
 (:objects
     shaker1 - shaker
     left right - hand
     shot1 shot2 - shot
     ingredient1 ingredient2 - ingredient
     cocktail1 - cocktail
     l0 l1 l2 - level
)
 (:init
  (ontable shaker1)
  (ontable shot1)
  (ontable shot2)
  (handempty left)
  (handempty right)
  (contains shaker1 ingredient1)
  (unshaked shaker1)
  (shaker-level shaker1 l1)
  (shaker-empty-level shaker1 l0)
  (clean shot2)
  (empty shot2)
  (next l0 l1)
  (next l1 l2)
  (cocktail-part1 cocktail1 ingredient1)
  (cocktail-part2 cocktail1 ingredient2)
)
 (:goal
  (and
     (contains shot2 cocktail1)
))
)
