(define (problem BLOCKS-LIFTED-DEMO-1)
  (:domain BLOCKS)

  (:objects A B C)

  (:init
    (ontable A)
    (clear B)
    (handempty)
  )

  (:goal
    (and
      (on A B)
    )
  )
)