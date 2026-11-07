(define (problem BLOCKS-LIFTED-DEMO-2)
  (:domain BLOCKS)

  (:objects A B C D E)

  (:init
    (ontable A)
    (ontable B)
    (ontable C)
    (clear D)
    (handempty)
  )

  (:goal
    (and
      (on A B)
      (on B C)
      (on C D)
    )
  )
)
